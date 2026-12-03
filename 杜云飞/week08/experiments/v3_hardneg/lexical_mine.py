#!/usr/bin/env python
"""词面难负例：用 TF-IDF(char 2-gram) 余弦找"字面最像但标签=0"的负例。

为什么不是 rank_bm25：本机没装（import 失败）。TF-IDF 余弦与 BM25 同属词面匹配家族，
在"挑字面重叠最高的负例"这个用途上几乎等价；差别只在 tf 饱和与长度归一化。
报告里会如实写"BM25 家族（TF-IDF 实现）"，不冒充原始 BM25。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_v3 import load_jsonl      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(HERE.parent.parent / "data/afqmc"))
    ap.add_argument("--fp_ratio", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mining_json", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train = load_jsonl(Path(args.data_dir) / "train.jsonl")
    positives = [r for r in train if int(r["label"]) == 1]
    neg_rows = [r for r in train if int(r["label"]) == 0]
    corpus = sorted({r["sentence2"] for r in neg_rows} | {r["sentence1"] for r in neg_rows})
    print(f"正例 {len(positives):,}  词面候选池 {len(corpus):,}")

    t0 = time.time()
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 2), min_df=1, sublinear_tf=True)
    Xd = vec.fit_transform(corpus)
    anchors = [r["sentence1"] for r in positives]
    Xq = vec.transform(anchors)
    nn = NearestNeighbors(n_neighbors=5, metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(Xd)
    dist, idx = nn.kneighbors(Xq, return_distance=True)
    sim = 1.0 - dist
    print(f"TF-IDF 近邻完成 {time.time() - t0:.0f}s  首邻居相似度中位 {np.median(sim[:, 0]):.3f}")

    neg_by_sent = defaultdict(list)
    all_sents = set()
    for r in train:
        all_sents.add(r["sentence1"]); all_sents.add(r["sentence2"])
        if int(r["label"]) == 0:
            neg_by_sent[r["sentence1"]].append(r["sentence2"])
            neg_by_sent[r["sentence2"]].append(r["sentence1"])
    global_pool = sorted(all_sents)

    used, out, fallback = [], [], 0
    for i, r in enumerate(positives):
        a, p = r["sentence1"], r["sentence2"]
        negative, s = None, None
        if rng.random() < args.fp_ratio:
            for j in range(idx.shape[1]):
                c = corpus[int(idx[i, j])]
                if c not in (a, p):
                    negative, s = c, float(sim[i, j])
                    break
        if negative is None:
            fallback += 1
            negs = [x for x in neg_by_sent.get(a, []) if x != p]
            negative = rng.choice(negs) if negs else a
            while negative in (a, p):
                negative = rng.choice(global_pool)
        else:
            used.append(s)
        out.append({"anchor": a, "positive": p, "negative": negative,
                    "lex_sim": s, "src_label": 1})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for x in out:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    mining = {
        "method": "TF-IDF(char 2-gram) cosine 近邻（BM25 家族；本机无 rank_bm25）",
        "fp_ratio": args.fp_ratio, "n_triplets": len(out),
        "n_lexical_used": len(used), "fallback_random": fallback,
        "lex_sim_mean": round(float(np.mean(used)), 4) if used else None,
        "lex_sim_p50": round(float(np.median(used)), 4) if used else None,
        "frac_lex_sim_gt_0.6": round(float(np.mean(np.array(used) > 0.6)), 4) if used else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.mining_json).write_text(json.dumps(mining, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(mining, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
