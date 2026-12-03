#!/usr/bin/env python
"""v3 训练脚本：triplet，可从已有 ckpt 续训，可吃自定义三元组。

与 v1 train_biencoder.py 的差异（刻意保持最小）：
  1. --init_ckpt      从上一轮的 ckpt 续训（迭代挖矿必须）
  2. --triplets       指定三元组 jsonl；不给就用 v1 的随机负例构造
  3. 记录每个 epoch 的 triplet loss 分布（loss>0 的比例 = "还没满足约束的三元组占比"）
     —— 这是判断"梯度是否被少数难样本垄断"的直接证据（机制 M5）
  4. 按 val AUC 存最优（AUC 与阈值无关；triplet 的 F1 会随阈值漂移，不适合当选择依据）
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "src"))

from lib_v3 import (BERT, PairRows, TripletRows, anisotropy, export_errors,  # noqa: E402
                    find_threshold, load_biencoder, load_jsonl, metrics_at,
                    score_pairs)
from dataset import TripletDataset                                            # noqa: E402
from evaluate import eval_biencoder                                           # noqa: E402
from model import build_biencoder                                             # noqa: E402


def triplet_loss_stats(emb_a, emb_p, emb_n, margin):
    """返回 (mean_loss, frac_unsatisfied, mean_pos_dist, mean_neg_dist)。"""
    d_ap = torch.pairwise_distance(emb_a, emb_p, p=2)
    d_an = torch.pairwise_distance(emb_a, emb_n, p=2)
    per = F.relu(d_ap - d_an + margin)
    return (per.mean(), (per > 0).float().mean(), d_ap.mean(), d_an.mean())


def mnrl_loss(emb_a, emb_p, emb_n, temp):
    """2-way softmax：logits = [sim(a,p)/τ, sim(a,n)/τ]，目标恒为第 0 类。

    与 triplet 的本质区别：没有绝对 margin，只要求"正例概率 > 负例概率"。
    即使负例非常难，模型也只需要把它排到后面一点点，不会因为"差 0.45 追不上"而塌缩。
    """
    sp = (emb_a * emb_p).sum(-1) / temp
    sn = (emb_a * emb_n).sum(-1) / temp
    logits = torch.stack([sp, sn], dim=-1)
    target = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    loss = F.cross_entropy(logits, target)
    frac = (sp <= sn).float().mean()          # 排序还没对的占比
    return loss, frac, (-sp).mean(), (-sn).mean()


def run_epoch(model, loader, optimizer, scheduler, device, margin, grad_accum, desc, loss_type="triplet", temp=0.05):
    model.train()
    total, fracs, n = 0.0, [], 0
    optimizer.zero_grad()
    for step, b in enumerate(tqdm(loader, desc=desc, leave=False)):
        ea = model.encode(b["input_ids_a"].to(device), b["attention_mask_a"].to(device),
                          b["token_type_ids_a"].to(device))
        ep = model.encode(b["input_ids_p"].to(device), b["attention_mask_p"].to(device),
                          b["token_type_ids_p"].to(device))
        en = model.encode(b["input_ids_n"].to(device), b["attention_mask_n"].to(device),
                          b["token_type_ids_n"].to(device))
        if loss_type == "mnrl":
            loss, frac, _, _ = mnrl_loss(ea, ep, en, temp)
        else:
            loss, frac, _, _ = triplet_loss_stats(ea, ep, en, margin)
        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        bs = ea.size(0)
        total += loss.item() * bs
        fracs.append(float(frac) * bs)
        n += bs
    return total / max(n, 1), sum(fracs) / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(HERE.parent.parent / "data/afqmc"))
    ap.add_argument("--triplets", default="", help="三元组 jsonl；空=用随机负例构造")
    ap.add_argument("--init_ckpt", default="", help="从该 ckpt 续训（迭代挖矿）")
    ap.add_argument("--bert_path", default=BERT)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_length", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--num_hidden_layers", type=int, default=4)
    ap.add_argument("--pool", default="mean")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loss", default="triplet", choices=["triplet", "mnrl"],
                    help="triplet=带 margin 的欧氏三元组；mnrl=2-way softmax（无 margin，抗塌缩）")
    ap.add_argument("--temp", type=float, default=0.05, help="mnrl 的温度")
    ap.add_argument("--max_epochs_no_improve", type=int, default=2,
                    help="val AUC 连续 N 个 epoch 不提升就早停（0=不早停）")
    ap.add_argument("--min_epochs", type=int, default=1)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    outdir = Path(args.outdir).resolve()
    (outdir / "ckpt").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    print(f"device={device} epochs={args.epochs} margin={args.margin} lr={args.lr} "
          f"init={args.init_ckpt or 'BERT'} triplets={args.triplets or 'random'}")

    # 训练三元组
    if args.triplets:
        trows = load_jsonl(args.triplets)
        train_ds = TripletRows(trows, tokenizer, args.max_length)
        print(f"自定义三元组: {len(train_ds):,}")
    else:
        train_ds = TripletDataset(Path(args.data_dir) / "train.jsonl", tokenizer, args.max_length)

    val_rows = load_jsonl(Path(args.data_dir) / "validation.jsonl")
    val_ds = PairRows(val_rows, tokenizer, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    model = build_biencoder(args.bert_path, pool=args.pool, num_hidden_layers=args.num_hidden_layers)
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print(f"从 {args.init_ckpt} 续训（epoch={ck.get('epoch')}, val_acc={ck.get('val_acc')}）")
    model.to(device)

    optimizer = AdamW([{"params": model.bert.parameters(), "lr": args.lr}], weight_decay=0.01)
    steps = max(1, len(train_loader) // args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * args.warmup_ratio), steps)

    best_auc, best_epoch, bad, log = -1.0, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, frac = run_epoch(model, train_loader, optimizer, scheduler, device,
                                      args.margin, args.grad_accum, f"R{epoch}/{args.epochs}",
                                      args.loss, args.temp)
        vm = eval_biencoder(model, val_loader, device)      # 与 v1 完全同口径
        # 直接复用 eval_biencoder 的相似度，避免同一批 val 再算一遍（省 ~8s/epoch）
        sims = np.array(vm["similarities"])
        labels = np.array(vm["labels"])
        m = metrics_at(labels, sims, vm["threshold"])
        m.update({"epoch": epoch, "train_loss": train_loss, "frac_unsatisfied": frac,
                  "elapsed_s": round(time.time() - t0, 1), "val_sims_mean": float(sims.mean())})
        log.append(m)
        print(f"Epoch {epoch}/{args.epochs} loss={train_loss:.4f} 未满足={frac:.3f} | "
              f"val acc={m['accuracy']:.4f} f1={m['f1_weighted']:.4f} auc={m['auc']:.4f} "
              f"thr={m['threshold']:.2f} margin={m['margin']:.3f} | {m['elapsed_s']}s")

        if m["auc"] > best_auc:
            best_auc, best_epoch, bad = m["auc"], epoch, 0
            torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                        "threshold": m["threshold"], "val_acc": m["accuracy"],
                        "val_f1": m["f1_weighted"], "val_auc": m["auc"],
                        "args": vars(args)}, outdir / "ckpt" / "biencoder_triplet_best.pt")
        else:
            bad += 1
            if args.max_epochs_no_improve and epoch >= args.min_epochs and bad >= args.max_epochs_no_improve:
                print(f"[early-stop] val AUC 连续 {bad} 轮不提升（best epoch={best_epoch}）")
                break

    torch.save({"epoch": len(log), "state_dict": model.state_dict(),
                "threshold": log[-1]["threshold"], "val_acc": log[-1]["accuracy"],
                "val_f1": log[-1]["f1_weighted"], "val_auc": log[-1]["auc"],
                "args": vars(args)}, outdir / "ckpt" / "biencoder_triplet_last.pt")
    (outdir / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"best_epoch={best_epoch} best_auc={best_auc:.4f} -> {outdir}")


if __name__ == "__main__":
    main()
