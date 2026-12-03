#!/usr/bin/env python
"""按"错例池 + 每个 anchor 取最近邻"的方式挖难负例，产出三元组。

为什么不能直接"把 anchor 自己的错例当负例"
--------------------------------------------
AFQMC 的一行是 (q1, q2, label)。同一个 q1 很少既出现在正例对、又出现在负例对里：
实测 10,573 个正例 anchor 中，只有 **19 个**（0.2%）在 FP 列表里有自己的错例。
所以"把错例挂到它自己的 anchor 上"在数据结构上做不到。

正确做法（本脚本）：把错例的句子当作**候选池**，对每个 anchor 在池里取**余弦最近**的一条。
这样既用上了"模型判错的样本"，又保证了"对当前 anchor 真的难"。

两个池：
  --pool errors  : 只用模型判错的负例句子（FP 的 sentence2）—— 忠实于"错例当负例"
  --pool all     : 用全部负例侧句子（v1 mine_hard_negatives 的做法）—— 上界参考
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_v3 import BERT, load_biencoder, load_jsonl      # noqa: E402
from transformers import BertTokenizer                   # noqa: E402


@torch.no_grad()
def embed(model, tok, texts, device, max_length=64, bs=128):
    out = []
    for i in range(0, len(texts), bs):
        e = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_length,
                return_tensors="pt").to(device)
        out.append(model.encode(**e).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(HERE.parent.parent / "data/afqmc"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--errors_csv", default="", help="pool=errors 时必填")
    ap.add_argument("--pool", choices=["errors", "all"], default="errors")
    ap.add_argument("--fp_ratio", type=float, default=1.0, help="多大比例的正例对换成挖到的难负例")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mining_json", required=True)
    ap.add_argument("--bert_path", default=BERT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_length", type=int, default=64)
    ap.add_argument("--sim_min", type=float, default=None, help="只接受该区间内的负例（难度上限/下限）")
    ap.add_argument("--sim_max", type=float, default=None)
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BertTokenizer.from_pretrained(args.bert_path)
    model, device = load_biencoder(args.ckpt, args.bert_path)
    train = load_jsonl(Path(args.data_dir) / "train.jsonl")

    # 候选池
    if args.pool == "errors":
        rows = list(csv.DictReader(open(args.errors_csv, encoding="utf-8-sig")))
        cand = [r["sentence2"] for r in rows if r["err"] == "FP"]
    else:
        cand = [r["sentence2"] for r in train if int(r["label"]) == 0]
        cand += [r["sentence1"] for r in train if int(r["label"]) == 0]
    pool = sorted(set(cand))
    print(f"候选池: {len(pool):,} 条（pool={args.pool}）")
    if len(pool) < 2:
        raise SystemExit(f"[abort] 候选池只有 {len(pool)} 条：模型可能已退化为全判负（FP=0），"
                         f"没有可挖的错例。这本身是结论：迭代循环在该状态下自终止。")

    positives = [r for r in train if int(r["label"]) == 1]
    anchors = [r["sentence1"] for r in positives]
    uniq_anchor = sorted(set(anchors))
    print(f"正例 {len(positives):,} 条，anchor 去重 {len(uniq_anchor):,}")

    t0 = time.time()
    pool_emb = embed(model, tok, pool, device, args.max_length)
    anchor_emb = embed(model, tok, uniq_anchor, device, args.max_length)
    print(f"编码完成 {time.time() - t0:.0f}s")

    # 每个 anchor 的 top-3（要排除自己的 positive）
    idx_of = {a: i for i, a in enumerate(uniq_anchor)}
    k = min(args.topk, len(pool))
    top_sim, top_idx = [], []
    for i in range(0, len(uniq_anchor), 512):
        sim = anchor_emb[i:i + 512] @ pool_emb.t()
        v, ix = torch.topk(sim, k=k, dim=1)
        top_sim.append(v)
        top_idx.append(ix)
    top_sim = torch.cat(top_sim).numpy()
    top_idx = torch.cat(top_idx).numpy()

    # 随机负例池（兜底 / ctrl 用）
    neg_by_sent = defaultdict(list)
    all_sents = set()
    for r in train:
        all_sents.add(r["sentence1"]); all_sents.add(r["sentence2"])
        if int(r["label"]) == 0:
            neg_by_sent[r["sentence1"]].append(r["sentence2"])
            neg_by_sent[r["sentence2"]].append(r["sentence1"])
    global_pool = sorted(all_sents)

    out, sims_used, fallback = [], [], 0
    for r in positives:
        a, p = r["sentence1"], r["sentence2"]
        negative, hsim = None, None
        if rng.random() < args.fp_ratio:
            row = idx_of[a]
            for j in range(k):
                cand_s = pool[int(top_idx[row, j])]
                s = float(top_sim[row, j])
                if cand_s in (a, p):
                    continue
                if args.sim_min is not None and s < args.sim_min:
                    continue
                if args.sim_max is not None and s > args.sim_max:
                    continue                  # 太难的先跳过，继续看更简单的那几条（降序）
                negative, hsim = cand_s, s
                break
        if negative is None:
            fallback += 1
            negs = [x for x in neg_by_sent.get(a, []) if x != p]
            negative = rng.choice(negs) if negs else a
            while negative in (a, p):
                negative = rng.choice(global_pool)
        else:
            sims_used.append(hsim)
        out.append({"anchor": a, "positive": p, "negative": negative,
                    "hard_neg_sim": hsim, "src_label": 1})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    mining = {
        "ckpt": args.ckpt, "pool": args.pool, "pool_size": len(pool),
        "fp_ratio": args.fp_ratio, "seed": args.seed, "n_triplets": len(out),
        "n_hard_neg_used": len(sims_used), "fallback_random": fallback,
        "hard_neg_sim_mean": round(float(sum(sims_used) / len(sims_used)), 4) if sims_used else None,
        "hard_neg_sim_p50": round(float(sorted(sims_used)[len(sims_used) // 2]), 4) if sims_used else None,
        "hard_neg_sim_min": round(min(sims_used), 4) if sims_used else None,
        "hard_neg_sim_max": round(max(sims_used), 4) if sims_used else None,
        "frac_sim_gt_0.9": round(float(sum(1 for s in sims_used if s > 0.9) / len(sims_used)), 4) if sims_used else None,
        "elapsed_s": round(time.time() - t0, 1),
        "note": "对每个 anchor 在候选池里取余弦最近的一条（排除自身 positive）；不是拿别人的错例硬塞",
    }
    Path(args.mining_json).write_text(json.dumps(mining, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(mining, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
