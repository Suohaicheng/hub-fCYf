"""
CrossEncoder 训练（交互型 / 精排）

输入 [CLS] s1 [SEP] s2 [SEP]，token_type_ids 区分两段，输出 2 类 logits，二分类交叉熵。
和 BiEncoder 用的是同一份 (sentence1, sentence2, label) 数据 —— 只是「读法」不同：
Bi 学「表示」（对比损失），Cross 学「判定」（分类损失）。

注意：Cross 的输出概率不一定要在 0.5 切；本脚本按 argmax 训练与选模型，
evaluate.py 里会额外报「按 val 标定的概率阈值」下的指标，用来和 Bi/跨域口径对齐。

用法（在 homework/ 下执行）：
  python train_crossencoder.py --model bert    --epochs 3
  python train_crossencoder.py --model roberta --epochs 3
  python train_crossencoder.py --model macbert --epochs 3

产物：outputs/checkpoints/cross_<model>_best.pt + outputs/logs/cross_<model>_*
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.data import build_crossencoder_loaders
from common.log import TrainLogger, count_params, get_device, human_time, set_seed
from common.metrics import eval_crossencoder
from common.model import build_crossencoder
from common.paths import CKPT_DIR, MODELS, resolve_model


def parse_args():
    ap = argparse.ArgumentParser(description="CrossEncoder 训练（LCQMC）")
    ap.add_argument("--model", default="bert", help="基模 alias（bert/roberta/macbert）或本地目录")
    ap.add_argument("--layers", default=4, type=int, help="BERT 层数；-1 = 用满 12 层")
    ap.add_argument("--epochs", default=3, type=int)
    ap.add_argument("--batch_size", default=32, type=int)
    ap.add_argument("--max_length", default=128, type=int, help="两句拼接后最大 token 数")
    ap.add_argument("--lr", default=2e-5, type=float)
    ap.add_argument("--head_lr_mult", default=5.0, type=float)
    ap.add_argument("--warmup_ratio", default=0.1, type=float)
    ap.add_argument("--grad_accum", default=1, type=int)
    ap.add_argument("--clip_grad", default=0.0, type=float,
                    help="梯度裁剪阈值；0=关闭。MPS 上逐参数 foreach 裁剪很慢，lr=2e-5 通常也不需要")
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--limit", default=0, type=int)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log_every", default=50, type=int)
    ap.add_argument("--select_metric", default="weighted_f1", choices=["weighted_f1", "pos_f1"])
    ap.add_argument("--tag", default="")
    return ap.parse_args()


def train_epoch(model, loader, optimizer, scheduler, criterion, device,
                epoch, total_epochs, grad_accum, logger, clip_grad=0.0):
    model.train()
    total_loss, total_correct, total_n = 0.0, 0, 0
    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Cross]",
                leave=False, disable=None)
    for step, batch in enumerate(pbar):
        logits = model(batch["input_ids"].to(device),
                       batch["attention_mask"].to(device),
                       batch["token_type_ids"].to(device))
        labels = batch["label"].to(device)
        loss = criterion(logits, labels)

        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            if clip_grad:
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(-1) == labels).sum().item()
        total_n += bs
        pbar.set_postfix(loss=f"{total_loss / total_n:.4f}", acc=f"{total_correct / total_n:.4f}")
        logger.log_step(epoch, step, loss.item(), scheduler.get_last_lr()[0])

    return total_loss / total_n, total_correct / total_n


def main():
    args = parse_args()
    set_seed(args.seed)

    model_dir = resolve_model(args.model)
    layers = None if args.layers < 0 else args.layers
    run = f"cross_{args.model}" + (f"_{args.tag}" if args.tag else "")

    config = {
        "run": run, "task": "crossencoder", "loss": "cross_entropy",
        "base_model_alias": args.model, "base_model": MODELS.get(args.model, {}).get("name", str(model_dir)),
        "model_dir": str(model_dir), "layers": layers or 12,
        "epochs": args.epochs, "batch_size": args.batch_size, "max_length": args.max_length,
        "lr": args.lr, "head_lr_mult": args.head_lr_mult, "seed": args.seed,
        "grad_accum": args.grad_accum, "train_limit": args.limit or None,
        "dataset": "lcqmc", "device": args.device, "torch": torch.__version__,
    }

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    logger = TrainLogger(run, config, log_every=args.log_every)

    try:
        print(f"设备: {device}  基模: {model_dir.name}  层数: {layers or 12}")
        tokenizer = BertTokenizer.from_pretrained(str(model_dir))
        print("构建 DataLoader（一次性 tokenize + 动态 padding）...")
        t0 = time.time()
        loaders = build_crossencoder_loaders(
            tokenizer, args.max_length, args.batch_size, args.limit, args.seed)
        print(f"  DataLoader 就绪 {human_time(time.time() - t0)}")

        model = build_crossencoder(str(model_dir), num_hidden_layers=layers).to(device)
        config["params"] = count_params(model)

        optimizer = AdamW([
            {"params": list(model.bert.parameters()), "lr": args.lr},
            {"params": list(model.dropout.parameters()) + list(model.classifier.parameters()),
             "lr": args.lr * args.head_lr_mult},
        ], weight_decay=0.01)

        total_steps = max(1, len(loaders["train"]) * args.epochs // args.grad_accum)
        warmup = int(total_steps * args.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)
        criterion = nn.CrossEntropyLoss()
        print(f"训练样本 {len(loaders['train'].dataset):,}  batch {len(loaders['train'])}  "
              f"总步数 {total_steps}  warmup {warmup}")

        ckpt_path = CKPT_DIR / f"{run}_best.pt"
        best_value, best_epoch = -1.0, 0

        for epoch in range(1, args.epochs + 1):
            t_epoch = time.time()
            train_loss, train_acc = train_epoch(
                model, loaders["train"], optimizer, scheduler, criterion, device,
                epoch, args.epochs, args.grad_accum, logger, args.clip_grad)
            val_m = eval_crossencoder(model, loaders["val"], device)
            elapsed = time.time() - t_epoch

            select = val_m["f1_pos"] if args.select_metric == "pos_f1" else val_m["f1_weighted"]
            print(f"Epoch {epoch}/{args.epochs} | loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                  f"val acc={val_m['accuracy']:.4f} f1(w)={val_m['f1_weighted']:.4f} "
                  f"f1(pos)={val_m['f1_pos']:.4f} auc={val_m['auc']:.4f} | {human_time(elapsed)}")

            logger.log_epoch(
                epoch=epoch, train_loss=round(float(train_loss), 6),
                train_accuracy=round(float(train_acc), 6),
                epoch_time_s=round(elapsed, 1),
                val_accuracy=round(val_m["accuracy"], 6),
                val_f1_weighted=round(val_m["f1_weighted"], 6),
                val_f1_pos=round(val_m["f1_pos"], 6),
                val_auc=round(float(val_m["auc"]), 6),
                lr=float(scheduler.get_last_lr()[0]),
            )

            if select > best_value:
                best_value, best_epoch = select, epoch
                torch.save({
                    "model_type": "crossencoder",
                    "state_dict": model.state_dict(),
                    # Cross 默认 argmax（=概率 0.5 切点）；这里仍存一个占位阈值方便统一读取
                    "threshold": 0.5,
                    "config": config,
                    "val_metrics": {k: val_m[k] for k in
                                    ("accuracy", "f1_weighted", "f1_pos", "auc", "threshold")},
                    "epoch": epoch,
                }, ckpt_path)
                print(f"  ✓ 保存最优 checkpoint（{args.select_metric}={select:.4f}）→ {ckpt_path.name}")

        logger.finalize(
            best_epoch=best_epoch, best_select_metric=args.select_metric,
            best_value=round(float(best_value), 6), ckpt=str(ckpt_path),
            params=config["params"],
            total_train_s=round(sum(e["epoch_time_s"] for e in logger.epochs), 1),
        )
        print(f"\n完成：{run}  最优 {args.select_metric}={best_value:.4f}（epoch {best_epoch}）")
        print(f"下一步：python evaluate.py --ckpt {ckpt_path}")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
