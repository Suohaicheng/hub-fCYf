#!/usr/bin/env python
"""按上一轮的错误重建三元组。

定义（关键）：
  FP = 真负例被判成相似 -> 这才是"难负例"的正确来源
  FN = 真正例被判成不相似 -> 只能当"难正例"，当负例用就是喂错标签

两种模式：
  replace_all : 100% 负例换成最难 FP（用户原计划的版本，用来复现"第二轮变差"）
  mixed       : 45% 负例换成 FP + 15% 正例换成 FN，其余保持随机（工程上常用的混合做法）

产物：
  <out>.jsonl     三元组（anchor/positive/negative + 元信息）
  MINING.json     挖矿档案：ckpt、阈值、FP/FN 数、用到的难度分布、fallback 数
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_v3 import load_jsonl      # noqa: E402


def read_errors(path):
    if not path or not Path(path).exists():
        return [], []
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    fp = [r for r in rows if r["err"] == "FP"]
    fn = [r for r in rows if r["err"] == "FN"]
    for r in fp + fn:
        r["sim"] = float(r["sim"])
    return fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(HERE.parent.parent / "data/afqmc"))
    ap.add_argument("--errors_csv", required=True, help="上一轮在 train 上导出的错例")
    ap.add_argument("--ckpt", required=True, help="挖矿所用 ckpt（写进档案）")
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--mode", choices=["replace_all", "mixed"], required=True)
    ap.add_argument("--fp_ratio", type=float, default=None)
    ap.add_argument("--fn_ratio", type=float, default=None)
    ap.add_argument("--neg_pool_frac", type=float, default=0.5,
                    help="跨 anchor 兜底时，从全局 FP 池的按难度前多少比例里随机（防止反复用同几条）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mining_json", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    fp_ratio = args.fp_ratio if args.fp_ratio is not None else (1.0 if args.mode == "replace_all" else 0.45)
    fn_ratio = args.fn_ratio if args.fn_ratio is not None else (0.0 if args.mode == "replace_all" else 0.15)
    rng = random.Random(args.seed)

    train = load_jsonl(Path(args.data_dir) / "train.jsonl")
    fp, fn = read_errors(args.errors_csv)
    print(f"FP（真负例判成相似）{len(fp)} 条, FN（真正例判成不相似）{len(fn)} 条")

    # FP：按 anchor 建池 + 全局池（按难度降序）
    fp_by_anchor = defaultdict(list)
    for r in sorted(fp, key=lambda x: -x["sim"]):
        fp_by_anchor[r["sentence1"]].append(r)
    fp_global_all = sorted(fp, key=lambda x: -x["sim"])
    # 兜底池：按难度取前 neg_pool_frac（默认前 50%），在这个池里随机。
    # 不能用"全局 top-N"（N 很小）——那会把 1 万个三元组压到同一小撮负例上，
    # 变量就从"难负例"变成"重复负例"，结论不可归因。
    k_pool = max(1, int(len(fp_global_all) * args.neg_pool_frac))
    fp_global = fp_global_all[:k_pool]

    fn_by_anchor = defaultdict(list)
    for r in sorted(fn, key=lambda x: x["sim"]):
        fn_by_anchor[r["sentence1"]].append(r)

    # 随机负例池（与 v1 TripletDataset 同构）
    neg_by_sent = defaultdict(list)
    all_sents = set()
    for r in train:
        all_sents.add(r["sentence1"]); all_sents.add(r["sentence2"])
        if int(r["label"]) == 0:
            neg_by_sent[r["sentence1"]].append(r["sentence2"])
            neg_by_sent[r["sentence2"]].append(r["sentence1"])
    global_pool = sorted(all_sents)

    positives = [r for r in train if int(r["label"]) == 1]
    out, used_hard_neg, used_hard_pos = [], [], []
    fallback_fp = 0
    use_count = defaultdict(int)
    for r in positives:
        a, p = r["sentence1"], r["sentence2"]
        use_hard = rng.random() < fp_ratio
        negative, hard_score = None, None
        if use_hard:
            cands = [x for x in fp_by_anchor.get(a, []) if x["sentence2"] != p]
            pick = rng.choice(cands[:5]) if cands else None
            if pick is None and fp_global:
                pick = rng.choice(fp_global)
            if pick is not None and pick["sentence2"] != p:
                negative, hard_score = pick["sentence2"], pick["sim"]
                used_hard_neg.append(hard_score)
                use_count[negative] += 1
            else:
                fallback_fp += 1
        if negative is None:
            negs = [x for x in neg_by_sent.get(a, []) if x != p]
            if negs:
                negative = rng.choice(negs)
            else:
                negative = a
                while negative in (a, p):
                    negative = rng.choice(global_pool)

        positive, hard_pos_score = p, None
        if fn_ratio > 0 and rng.random() < fn_ratio:
            cands = fn_by_anchor.get(a, [])
            if cands:
                pick = rng.choice(cands[:5])
                positive, hard_pos_score = pick["sentence2"], pick["sim"]
                used_hard_pos.append(hard_pos_score)

        out.append({"anchor": a, "positive": positive, "negative": negative,
                    "hard_neg_sim": hard_score, "hard_pos_sim": hard_pos_score,
                    "src_label": 1})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    mining = {
        "ckpt": args.ckpt, "threshold": args.threshold, "mode": args.mode,
        "fp_ratio": fp_ratio, "fn_ratio": fn_ratio, "seed": args.seed,
        "n_triplets": len(out), "n_fp_available": len(fp), "n_fn_available": len(fn),
        "n_hard_neg_used": len(used_hard_neg), "n_hard_pos_used": len(used_hard_pos),
        "fallback_fp": fallback_fp,
        "distinct_hard_neg": len(use_count),
        "max_reuse_single_neg": max(use_count.values()) if use_count else 0,
        "neg_pool_size": k_pool,
        "hard_neg_sim_mean": round(sum(used_hard_neg) / len(used_hard_neg), 4) if used_hard_neg else None,
        "hard_neg_sim_max": round(max(used_hard_neg), 4) if used_hard_neg else None,
        "hard_neg_sim_min": round(min(used_hard_neg), 4) if used_hard_neg else None,
        "hard_pos_sim_mean": round(sum(used_hard_pos) / len(used_hard_pos), 4) if used_hard_pos else None,
        "triplets_path": str(args.out),
        "note": "replace_all=100% 负例换成 FP；mixed=45% FP + 15% FN(难正例) + 其余随机",
    }
    Path(args.mining_json).write_text(json.dumps(mining, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(mining, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
