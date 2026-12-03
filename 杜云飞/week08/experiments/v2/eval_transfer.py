#!/usr/bin/env python
"""跨数据集迁移评估（G1/G2 的评估端）：拿一个域内 ckpt，到另一个数据集上评。

两种口径必须分开报，否则结论会自相矛盾：
  1. **重搜阈值**：在目标域 val 上重新搜阈值。衡量「表征有多可迁移」。
  2. **沿用源域阈值**：完全不看目标域标签，直接拿源域搜出来的阈值判决。
     衡量「换域不重训、不校准能不能直接用」，这是工程上真正会遇到的情况。

用法：
    python experiments/v2/eval_transfer.py \
        --ckpt experiments/v1/runs/ablation-epochs-3/ckpt/biencoder_cosine_best.pt \
        --data_dir data/lcqmc --outdir experiments/v2/runs/g1-afqmc3ep-to-lcqmc
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from transformers import BertTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from model import build_biencoder      # noqa: E402
from train_v2 import BiEncoderV2       # noqa: E402


def load_rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


@torch.no_grad()
def scores_of(model, rows, tok, device, max_length=64):
    out = []
    for i in range(0, len(rows), 64):
        block = rows[i:i + 64]
        ea = tok([r["sentence1"] for r in block], padding=True, truncation=True,
                 max_length=max_length, return_tensors="pt")
        eb = tok([r["sentence2"] for r in block], padding=True, truncation=True,
                 max_length=max_length, return_tensors="pt")
        va = model.encode(ea["input_ids"].to(device), ea["attention_mask"].to(device),
                          ea["token_type_ids"].to(device))
        vb = model.encode(eb["input_ids"].to(device), eb["attention_mask"].to(device),
                          eb["token_type_ids"].to(device))
        out.extend(F.cosine_similarity(va, vb).cpu().tolist())
    return np.array(out)


def metrics(labels, sims, thr):
    pred = (sims >= thr).astype(int)
    return {
        "threshold": float(thr),
        "n": int(len(labels)),
        "majority_base": float(max(labels.mean(), 1 - labels.mean())),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_acc": float(balanced_accuracy_score(labels, pred)),
        "f1_weighted": float(f1_score(labels, pred, average="weighted", zero_division=0)),
        "f1_pos": float(f1_score(labels, pred, average="binary", zero_division=0)),
        "auc": float(roc_auc_score(labels, sims)),
        "acc_minus_majority": float(accuracy_score(labels, pred) - max(labels.mean(), 1 - labels.mean())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", default="data/lcqmc")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--bert_path", default="D:/AI_learn/Model/bert-base-chinese")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    saved = ck.get("args", {}) or {}
    base = build_biencoder(args.bert_path, pool=saved.get("pool", "mean"),
                           num_hidden_layers=saved.get("num_hidden_layers", 4))
    model = BiEncoderV2(base, proj_dim=int(saved.get("proj_dim") or 0))
    model.load_state_dict(ck["state_dict"], strict=True)
    model.to(device).eval()

    rows = load_rows(ROOT / args.data_dir / f"{args.split}.jsonl")
    labels = np.array([int(r["label"]) for r in rows])
    tok = BertTokenizer.from_pretrained(args.bert_path)
    sims = scores_of(model, rows, tok, device)

    # 1) 目标域重搜阈值（与训练口径一致：weighted-F1 最优）
    best_t, best_v = 0.5, -1
    for t in np.linspace(0, 1, 201):
        v = f1_score(labels, (sims >= t).astype(int), average="weighted", zero_division=0)
        if v > best_v:
            best_v, best_t = v, t

    res = {
        "ckpt": args.ckpt,
        "source_epoch": ck.get("epoch"),
        "source_threshold": ck.get("threshold"),
        "target_data": args.data_dir,
        "label": args.label or Path(args.ckpt).parent.parent.name,
        "retuned": metrics(labels, sims, best_t),
    }
    if ck.get("threshold") is not None:
        res["source_threshold_kept"] = metrics(labels, sims, ck["threshold"])
    res["sim_mean"] = float(sims.mean())
    res["sim_pos_mean"] = float(sims[labels == 1].mean()) if (labels == 1).any() else None
    res["sim_neg_mean"] = float(sims[labels == 0].mean()) if (labels == 0).any() else None

    if args.outdir:
        out = Path(args.outdir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        (out / "transfer.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "ckpt"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
