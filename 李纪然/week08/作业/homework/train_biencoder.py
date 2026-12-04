"""
BiEncoder 训练（表示型 / 双塔）

两种损失：
  CosineEmbeddingLoss  正例把 cos 拉向 1；负例只要 cos < margin 就不再产生梯度
  TripletLoss          只约束相对远近：d(a,p) + margin < d(a,n)（向量已 L2 归一化）

评估：输出连续余弦相似度 → 在 val 上搜阈值 → 再算 Acc / F1(w) / F1(正例)。
换了基模、换了数据集，相似度分布都会变 → 阈值必须重标，所以阈值写进 checkpoint。

用法（在 homework/ 下执行）：
  python train_biencoder.py --model bert    --loss cosine  --epochs 3
  python train_biencoder.py --model roberta --loss cosine  --epochs 3
  python train_biencoder.py --model bert    --loss triplet --epochs 3
  python train_biencoder.py --model bert --loss cosine --layers 12 --tag full12

产物：
  outputs/checkpoints/<run>_best.pt     最优权重 + 阈值 + 配置 + val 指标
  outputs/logs/<run>_train.json         每 epoch 指标 + 总结
  outputs/logs/<run>_steps.jsonl        每 50 步 loss（画曲线用）
  outputs/logs/<run>_console.log        完整输出
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.data import build_biencoder_loaders, build_triplet_loaders
from common.log import TrainLogger, count_params, get_device, human_time, set_seed
from common.metrics import eval_biencoder
from common.model import build_biencoder
from common.paths import CKPT_DIR, MODELS, resolve_model


def parse_args():
    ap = argparse.ArgumentParser(description="BiEncoder 训练（LCQMC）")
    ap.add_argument("--model", default="bert", help="基模 alias（bert/roberta/macbert）或本地目录")
    ap.add_argument("--loss", default="cosine", choices=["cosine", "triplet"])
    ap.add_argument("--pool", default="mean", choices=["cls", "mean", "max"])
    ap.add_argument("--layers", default=4, type=int, help="BERT 层数；-1 = 用满 12 层")
    ap.add_argument("--epochs", default=3, type=int)
    ap.add_argument("--batch_size", default=32, type=int)
    ap.add_argument("--max_length", default=64, type=int, help="单句最大 token 数")
    ap.add_argument("--lr", default=2e-5, type=float)
    ap.add_argument("--head_lr_mult", default=5.0, type=float)
    ap.add_argument("--warmup_ratio", default=0.1, type=float)
    ap.add_argument("--margin", default=0.3, type=float)
    ap.add_argument("--grad_accum", default=1, type=int)
    ap.add_argument("--clip_grad", default=0.0, type=float,
                    help="梯度裁剪阈值；0=关闭。MPS 上逐参数 foreach 裁剪很慢，lr=2e-5 通常也不需要")
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--limit", default=0, type=int, help="只用前 N 条训练（冒烟测试）")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log_every", default=50, type=int)
    ap.add_argument("--select_metric", default="weighted_f1", choices=["weighted_f1", "pos_f1"])
    ap.add_argument("--tag", default="", help="输出后缀，避免覆盖同名实验")
    return ap.parse_args()


def train_epoch(model, loader, optimizer, scheduler, device, epoch, total_epochs,
                loss_type, margin, grad_accum, logger, clip_grad=0.0):
    model.train()
    total_loss, total_n = 0.0, 0
    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [{loss_type}]",
                leave=False, disable=None)
    for step, batch in enumerate(pbar):
        a = {"input_ids": batch["input_ids_a"].to(device),
             "attention_mask": batch["attention_mask_a"].to(device),
             "token_type_ids": batch["token_type_ids_a"].to(device)}

        if loss_type == "cosine":
            b = {"input_ids": batch["input_ids_b"].to(device),
                 "attention_mask": batch["attention_mask_b"].to(device),
                 "token_type_ids": batch["token_type_ids_b"].to(device)}
            u, v = model(a, b)
            target = batch["label"].to(device).float() * 2 - 1     # 0/1 → -1/+1
            loss = F.cosine_embedding_loss(u, v, target, margin=margin)
        else:
            p = {"input_ids": batch["input_ids_p"].to(device),
                 "attention_mask": batch["attention_mask_p"].to(device),
                 "token_type_ids": batch["token_type_ids_p"].to(device)}
            n = {"input_ids": batch["input_ids_n"].to(device),
                 "attention_mask": batch["attention_mask_n"].to(device),
                 "token_type_ids": batch["token_type_ids_n"].to(device)}
            u, v, w = model.encode(**a), model.encode(**p), model.encode(**n)
            # 向量已归一化，欧氏距离与余弦距离单调等价
            loss = F.triplet_margin_loss(u, v, w, margin=margin)

        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            if clip_grad:
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        bs = a["input_ids"].size(0)     # triplet 的 batch 没有 label 字段
        total_loss += loss.item() * bs
        total_n += bs
        pbar.set_postfix(loss=f"{total_loss / total_n:.4f}")
        logger.log_step(epoch, step, loss.item(), scheduler.get_last_lr()[0])

    return total_loss / total_n


def main():
    args = parse_args()
    set_seed(args.seed)

    model_dir = resolve_model(args.model)
    layers = None if args.layers < 0 else args.layers
    run = f"bi_{args.model}_{args.loss}" + (f"_{args.tag}" if args.tag else "")

    config = {
        "run": run, "task": "biencoder", "loss": args.loss, "pool": args.pool,
        "base_model_alias": args.model, "base_model": MODELS.get(args.model, {}).get("name", str(model_dir)),
        "model_dir": str(model_dir), "layers": layers or 12,
        "epochs": args.epochs, "batch_size": args.batch_size, "max_length": args.max_length,
        "lr": args.lr, "head_lr_mult": args.head_lr_mult, "margin": args.margin,
        "seed": args.seed, "grad_accum": args.grad_accum, "train_limit": args.limit or None,
        "dataset": "lcqmc", "device": args.device,
        "torch": torch.__version__,
    }

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    logger = TrainLogger(run, config, log_every=args.log_every)

    try:
        print(f"设备: {device}  基模: {model_dir.name}  层数: {layers or 12}  损失: {args.loss}")
        tokenizer = BertTokenizer.from_pretrained(str(model_dir))
        print("构建 DataLoader（一次性 tokenize + 动态 padding）...")
        t0 = time.time()
        if args.loss == "cosine":
            loaders = build_biencoder_loaders(
                tokenizer, args.max_length, args.batch_size, args.limit, args.seed)
        else:
            loaders = build_triplet_loaders(
                tokenizer, args.max_length, args.batch_size, args.limit, args.seed)
        print(f"  DataLoader 就绪 {human_time(time.time() - t0)}")

        print("构建模型...")
        model = build_biencoder(str(model_dir), pool=args.pool,
                                num_hidden_layers=layers).to(device)
        config["params"] = count_params(model)

        bert_params = list(model.bert.parameters())
        head_params = list(model.dropout.parameters())
        optimizer = AdamW([
            {"params": bert_params, "lr": args.lr},
            {"params": head_params, "lr": args.lr * args.head_lr_mult},
        ], weight_decay=0.01)

        total_steps = max(1, len(loaders["train"]) * args.epochs // args.grad_accum)
        warmup = int(total_steps * args.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)
        print(f"训练样本 {len(loaders['train'].dataset):,}  batch {len(loaders['train'])}  "
              f"总步数 {total_steps}  warmup {warmup}")

        ckpt_path = CKPT_DIR / f"{run}_best.pt"
        best_value, best_epoch, best_thr = -1.0, 0, 0.5

        for epoch in range(1, args.epochs + 1):
            t_epoch = time.time()
            train_loss = train_epoch(model, loaders["train"], optimizer, scheduler, device,
                                     epoch, args.epochs, args.loss, args.margin,
                                     args.grad_accum, logger, args.clip_grad)
            val_m = eval_biencoder(model, loaders["val"], device)     # 每 epoch 重标阈值
            elapsed = time.time() - t_epoch

            select = val_m["f1_pos"] if args.select_metric == "pos_f1" else val_m["f1_weighted"]
            print(f"Epoch {epoch}/{args.epochs} | loss={train_loss:.4f} | "
                  f"val acc={val_m['accuracy']:.4f} f1(w)={val_m['f1_weighted']:.4f} "
                  f"f1(pos)={val_m['f1_pos']:.4f} thr={val_m['threshold']:.3f} "
                  f"auc={val_m['auc']:.4f} | {human_time(elapsed)}")

            logger.log_epoch(
                epoch=epoch, train_loss=round(float(train_loss), 6),
                epoch_time_s=round(elapsed, 1),
                val_accuracy=round(val_m["accuracy"], 6),
                val_f1_weighted=round(val_m["f1_weighted"], 6),
                val_f1_pos=round(val_m["f1_pos"], 6),
                val_auc=round(float(val_m["auc"]), 6),
                threshold=round(val_m["threshold"], 4),
                lr=float(scheduler.get_last_lr()[0]),
            )

            if select > best_value:
                best_value, best_epoch, best_thr = select, epoch, val_m["threshold"]
                torch.save({
                    "model_type": "biencoder",
                    "state_dict": model.state_dict(),
                    "threshold": float(best_thr),
                    "config": config,
                    "val_metrics": {k: val_m[k] for k in
                                    ("accuracy", "f1_weighted", "f1_pos", "auc", "threshold")},
                    "epoch": epoch,
                }, ckpt_path)
                print(f"  ✓ 保存最优 checkpoint（{args.select_metric}={select:.4f}）→ {ckpt_path.name}")

        logger.finalize(
            best_epoch=best_epoch, best_select_metric=args.select_metric,
            best_value=round(float(best_value), 6), threshold=round(float(best_thr), 4),
            ckpt=str(ckpt_path), params=config["params"],
            total_train_s=round(sum(e["epoch_time_s"] for e in logger.epochs), 1),
        )
        print(f"\n完成：{run}  最优 {args.select_metric}={best_value:.4f}（epoch {best_epoch}，"
              f"阈值 {best_thr:.3f}）")
        print(f"下一步：python evaluate.py --ckpt {ckpt_path}")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
