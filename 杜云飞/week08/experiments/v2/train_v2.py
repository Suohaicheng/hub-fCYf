#!/usr/bin/env python
"""v2 训练脚本：在 v1 的 train_biencoder.py 之上增加四个「v1 没有开关」的实验维度。

为什么另起一个脚本而不是改 src/train_biencoder.py
--------------------------------------------------
v1 的 24 个 run 已经跑完并归档，代码指纹记录在 experiments/v1/code_snapshot.json 里。
改 src/ 会让 v1 的 MANIFEST 全部标上 drift（代码漂移），历史结论的可复现性立刻变弱。
所以 v2 的扩展全部写在新文件里，v1 一行不动。

新增维度（每个都对应 plan.json 里的一条 run）
--------------------------------------------
1. --freeze_backbone + --proj_dim
   冻结 BERT，只训一个投影头（Linear 768→d）。用来回答「不微调、只用预训练特征行不行」。
   v1 的 BiEncoder 只有 dropout（无参数），只冻结不接头就没有可训练参数，实验没有意义。
2. --loss batch_hard
   同 batch 内选最难的负例，triplet 形式：
       loss = mean( relu(margin - sim(a,p) + max_{j≠i} sim(a_i, b_j)) )
   这是 v1「离线挖矿」的在线版本，用来回答「难负例负收益是不是离线挖矿太极端造成的」。
3. --loss simcse
   无监督 SimCSE：同一句过两次 dropout 当正例，batch 内其他句当负例（InfoNCE, τ=0.05）。
   只用句对里的句子当语料，**不看标签**——它是「纯自监督」路线的对照。
4. --num_train
   训练集分层抽样（保持正负比），用于训练集规模 scaling 曲线。
5. --init_ckpt
   从已有 checkpoint 继续训（课程式难负例 D1、LCQMC 预热→AFQMC 微调 G2 都要用）。

口径与 v1 完全一致：同一个 eval_biencoder、同一个阈值搜索、同样按 val_f1 存最优、同样的
AdamW + 分层 lr + 线性 warmup。所以同 epoch 数的数字可以直接和 v1 对比。

用法：
    python experiments/v2/train_v2.py --loss cosine --freeze_backbone --proj_dim 256 \
        --epochs 1 --outdir experiments/v2/runs/a2-frozen-1ep
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # 与 v1 一致，避免 Windows OpenMP 冲突

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent.parent   # 项目根目录
sys.path.insert(0, str(ROOT / "src"))

from dataset import PairDataset, TripletDataset, encode_single  # noqa: E402  v1 的数据集，直接复用
from evaluate import eval_biencoder                    # noqa: E402  v1 的评估（阈值搜索口径一致）
from model import build_biencoder                       # noqa: E402


# ---------------------------------------------------------------- 模型
class BiEncoderV2(nn.Module):
    """BiEncoder + 可选投影头；接口与 v1 的 BiEncoder 完全一致（encode/forward）。

    投影头是 A2 实验的核心：冻结 BERT 时，可训练参数只剩这个 Linear，
    于是「冻结 vs 全量微调」的比较就是「线性探针 vs 微调」的标准对比。
    """

    def __init__(self, base, proj_dim=0, dropout=0.1):
        super().__init__()
        self.bert = base.bert            # 复用已构建好的 BERT 骨干（可能被冻结）
        self.pool = base.pool
        self.dropout = nn.Dropout(dropout)
        hidden = self.bert.config.hidden_size
        # proj_dim=0 时投影为恒等，保持与 v1 结构一致（便于与 v1 ckpt 互操作）
        self.proj = nn.Linear(hidden, proj_dim) if proj_dim else nn.Identity()

    def encode(self, input_ids, attention_mask, token_type_ids):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        vec = self._pool(out.last_hidden_state, attention_mask)
        vec = self.proj(self.dropout(vec))
        return F.normalize(vec, p=2, dim=-1)

    def _pool(self, last_hidden, attention_mask):
        if self.pool == "cls":
            return last_hidden[:, 0, :]
        mask = attention_mask.unsqueeze(-1).float()
        if self.pool == "mean":
            return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        masked = last_hidden + (1 - mask) * (-1e9)
        return masked.max(dim=1).values

    def forward(self, batch_a, batch_b):
        return self.encode(**batch_a), self.encode(**batch_b)


class SimCSEDataset(PairDataset):
    """只取 sentence1 当无标签语料；正例由 dropout 两次生成，标签不参与训练。"""

    def __getitem__(self, idx):
        return encode_single(self.tokenizer, self.rows[idx]["sentence1"], self.max_length)


# ---------------------------------------------------------------- 损失
def loss_cosine(emb_a, emb_b, labels, margin, aux=None):
    target = labels.float() * 2 - 1
    return F.cosine_embedding_loss(emb_a, emb_b, target, margin=margin)


def loss_batch_hard(emb_a, emb_b, labels, margin, aux=None):
    """batch 内最难负例（triplet 形式，余弦相似度版）。

    与 v1 的离线挖矿区别：负例每步都在变，难度随模型当前状态自适应，
    不会像离线挖矿那样把「当前模型的近邻」一次性写死成训练集。
    """
    sim = emb_a @ emb_b.t()                              # (B,B) 相似度矩阵
    b = sim.size(0)
    same = torch.eye(b, dtype=torch.bool, device=sim.device)
    pos = sim.diag()                                     # 对角=真实正例对
    neg_sim = sim.masked_fill(same, -2.0)                 # 屏蔽正例，只留其他句
    hard = neg_sim.max(dim=1).values                      # 每行最难的负例
    return F.relu(margin - pos + hard).mean()


def loss_simcse(emb1, emb2, labels, margin, aux=None):
    """无监督 SimCSE 的 InfoNCE：同句两次 dropout 为正例，batch 内其余为负例。"""
    temp = aux.get("temp", 0.05)
    logits = (emb1 @ emb2.t()) / temp
    target = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, target)


LOSSES = {
    "cosine": loss_cosine,
    "triplet": None,          # triplet 走 v1 的三元组逻辑，单独实现
    "batch_hard": loss_batch_hard,
    "simcse": loss_simcse,
}


# ---------------------------------------------------------------- 训练循环
def run_epoch(model, loader, optimizer, scheduler, device, args, epoch):
    model.train()
    total, n = 0.0, 0
    optimizer.zero_grad()
    desc = f"Epoch {epoch}/{args.epochs} [{args.loss}]"
    for step, batch in enumerate(tqdm(loader, desc=desc, leave=False)):
        if args.loss == "triplet":
            emb_a = model.encode(batch["input_ids_a"].to(device), batch["attention_mask_a"].to(device),
                                 batch["token_type_ids_a"].to(device))
            emb_p = model.encode(batch["input_ids_p"].to(device), batch["attention_mask_p"].to(device),
                                 batch["token_type_ids_p"].to(device))
            emb_n = model.encode(batch["input_ids_n"].to(device), batch["attention_mask_n"].to(device),
                                 batch["token_type_ids_n"].to(device))
            loss = F.triplet_margin_loss(emb_a, emb_p, emb_n, margin=args.margin)
            bs = emb_a.size(0)
        elif args.loss == "simcse":
            ids = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            tt = batch["token_type_ids"].to(device)
            emb1 = model.encode(ids, am, tt)              # 第一次 dropout
            emb2 = model.encode(ids, am, tt)              # 第二次 dropout（正例）
            loss = loss_simcse(emb1, emb2, None, args.margin, {"temp": args.temp})
            bs = ids.size(0)
        else:
            emb_a, emb_b = model(batch_a_of(batch, device), batch_b_of(batch, device))
            loss = LOSSES[args.loss](emb_a, emb_b, batch["label"].to(device), args.margin)
            bs = emb_a.size(0)

        (loss / args.grad_accum).backward()
        if (step + 1) % args.grad_accum == 0:
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total += loss.item() * bs
        n += bs
        if step % 20 == 0:
            tqdm.write(f"  step {step}/{len(loader)} loss={total / max(n, 1):.4f}")
    return total / max(n, 1)


def batch_a_of(batch, device):
    return {
        "input_ids": batch["input_ids_a"].to(device),
        "attention_mask": batch["attention_mask_a"].to(device),
        "token_type_ids": batch["token_type_ids_a"].to(device),
    }


def batch_b_of(batch, device):
    return {
        "input_ids": batch["input_ids_b"].to(device),
        "attention_mask": batch["attention_mask_b"].to(device),
        "token_type_ids": batch["token_type_ids_b"].to(device),
    }


# ---------------------------------------------------------------- 主流程
def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    outdir = Path(args.outdir).resolve()
    (outdir / "ckpt").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备={device} loss={args.loss} freeze={args.freeze_backbone} proj={args.proj_dim} "
          f"epochs={args.epochs} num_train={args.num_train} init={args.init_ckpt}")

    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    data_dir = Path(args.data_dir)

    # ── 数据：triplet 用三元组，simcse 用无标签单句，其余用句对 ────────────
    if args.loss == "triplet":
        train_ds = TripletDataset(data_dir / "train.jsonl", tokenizer, args.max_length)
    elif args.loss == "simcse":
        train_ds = SimCSEDataset(data_dir / "train.jsonl", tokenizer, args.max_length)
    else:
        train_ds = PairDataset(data_dir / "train.jsonl", tokenizer, args.max_length)

    if args.num_train and args.num_train > 0:
        if hasattr(train_ds, "rows"):
            train_ds.rows = stratified_subset(train_ds, args.num_train, args.seed)
        else:                                   # TripletDataset 存的是 triplets，直接截断
            rng = random.Random(args.seed)
            rng.shuffle(train_ds.triplets)
            train_ds.triplets = train_ds.triplets[: args.num_train]
        print(f"  训练集抽样：{len(train_ds)} 条")

    val_ds = PairDataset(data_dir / "validation.jsonl", tokenizer, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"  train={len(train_ds):,}  val={len(val_ds):,}  batch={args.batch_size}")

    # ── 模型 ──────────────────────────────────────────────────────────────
    base = build_biencoder(bert_path=args.bert_path, pool=args.pool,
                          num_hidden_layers=args.num_hidden_layers)
    model = BiEncoderV2(base, proj_dim=args.proj_dim).to(device)

    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"  从 {args.init_ckpt} 初始化：missing={len(missing)} unexpected={len(unexpected)}")

    if args.freeze_backbone:
        for p in model.bert.parameters():
            p.requires_grad = False
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  冻结 BERT：可训练参数 {n_train:,}（{n_train / 1e6:.3f}M）")

    trainable = [p for p in model.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("bert.")]
    bert_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("bert.")]
    groups = []
    if bert_params:
        groups.append({"params": bert_params, "lr": args.lr})
    if head_params:
        groups.append({"params": head_params, "lr": args.lr * args.head_lr_mult})
    optimizer = AdamW(groups, weight_decay=0.01)

    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps)
    print(f"  total_steps={total_steps} warmup={int(total_steps * args.warmup_ratio)}")

    # ── 训练 + 每 epoch 验证（与 v1 完全同口径）──────────────────────────
    ckpt_path = outdir / "ckpt" / f"biencoder_{args.loss}_best.pt"
    best_f1, log = 0.0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, optimizer, scheduler, device, args, epoch)
        vm = eval_biencoder(model, val_loader, device)
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{args.epochs} | loss={train_loss:.4f} | "
              f"val_acc={vm['accuracy']:.4f} val_f1={vm['f1']:.4f} thr={vm['threshold']:.2f} | {elapsed:.0f}s")
        log.append({"epoch": epoch, "train_loss": train_loss, "val_acc": vm["accuracy"],
                    "val_f1": vm["f1"], "threshold": vm["threshold"], "elapsed_s": elapsed,
                    "val_auc": vm["auc"]})
        if vm["f1"] > best_f1:
            best_f1 = vm["f1"]
            torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                        "threshold": vm["threshold"], "val_acc": vm["accuracy"],
                        "val_f1": vm["f1"], "args": vars(args)}, ckpt_path)
            print(f"  ✓ 保存最优 ckpt (val_f1={best_f1:.4f})")

    (outdir / f"biencoder_{args.loss}_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "train_summary.json").write_text(json.dumps({
        "loss": args.loss, "epochs": args.epochs, "best_val_f1": best_f1,
        "args": vars(args), "log": log,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成：best_val_f1={best_f1:.4f}  ckpt={ckpt_path}")


def stratified_subset(ds: PairDataset, n: int, seed: int):
    """按标签分层抽 n 条，保持正负比；用于训练集规模 scaling。"""
    rows = ds.rows
    pos = [r for r in rows if int(r.get("label", 0)) == 1]
    neg = [r for r in rows if int(r.get("label", 0)) == 0]
    rng = random.Random(seed)
    n_pos = min(len(pos), round(n * len(pos) / max(len(rows), 1)))
    n_neg = min(len(neg), n - n_pos)
    picked = rng.sample(pos, n_pos) + rng.sample(neg, n_neg)
    rng.shuffle(picked)
    return picked


def parse_args():
    p = argparse.ArgumentParser(description="v2 BiEncoder 训练（扩展维度）")
    p.add_argument("--bert_path", default="D:/AI_learn/Model/bert-base-chinese")
    p.add_argument("--data_dir", default=str(ROOT / "data" / "afqmc"))
    p.add_argument("--loss", default="cosine", choices=["cosine", "triplet", "batch_hard", "simcse"])
    p.add_argument("--pool", default="mean", choices=["cls", "mean", "max"])
    p.add_argument("--num_hidden_layers", default=4, type=int)
    p.add_argument("--epochs", default=1, type=int)
    p.add_argument("--batch_size", default=32, type=int)
    p.add_argument("--max_length", default=64, type=int)
    p.add_argument("--lr", default=2e-5, type=float)
    p.add_argument("--head_lr_mult", default=5.0, type=float)
    p.add_argument("--warmup_ratio", default=0.1, type=float)
    p.add_argument("--grad_accum", default=1, type=int)
    p.add_argument("--margin", default=0.3, type=float)
    p.add_argument("--temp", default=0.05, type=float, help="SimCSE 的 InfoNCE 温度")
    p.add_argument("--freeze_backbone", action="store_true")
    p.add_argument("--proj_dim", default=0, type=int, help="0=恒等（与 v1 同构）；256=线性探针")
    p.add_argument("--num_train", default=0, type=int, help="0=全量；否则分层抽样")
    p.add_argument("--init_ckpt", default="", type=str, help="从已有 ckpt 继续训（课程/预热实验）")
    p.add_argument("--outdir", default="", type=str)
    p.add_argument("--seed", default=42, type=int)
    return p.parse_args()


if __name__ == "__main__":
    main()
