"""
词面基线：BM25 + 字符 Jaccard（不训练，用来给 BERT 定一个锚）

为什么作业里还要跑基线：
  换了数据集之后，「BERT 到底比字面匹配强多少」这个结论必须重新算一遍。
  LCQMC 是通用问句，字面重叠比 AFQMC 低，BM25 的 F1 会比在 AFQMC 上更差 ——
  这正是「语义匹配」值钱的地方。

BM25 实现：中文字符 bigram 作为词项，k1=1.5 / b=0.75；
句对打分取两个方向平均，保证对称。

产物：outputs/results/bm25.json、outputs/results/jaccard.json
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.data import DATASETS, load_pairs
from common.metrics import binary_metrics, find_best_threshold
from common.paths import RESULT_DIR

TARGETS = [("lcqmc", "validation"), ("lcqmc", "test"), ("bq", "validation"), ("afqmc", "validation")]


def tokens(text: str) -> list[str]:
    """字符 bigram（中文短句不需要分词，bigram 比单字更有区分度）"""
    chars = list(text.replace(" ", ""))
    if len(chars) < 2:
        return chars
    return [a + b for a, b in zip(chars, chars[1:])]


class BM25:
    def __init__(self, corpus: list[str], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [tokens(t) for t in corpus]
        self.df = Counter()
        for d in self.docs:
            self.df.update(set(d))
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(1, self.N)
        self.tf = [Counter(d) for d in self.docs]

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def score(self, query: str, doc: str) -> float:
        """q=query，d=doc；df/idf/avgdl 来自训练语料，doc 可以是任意新句子"""
        q = set(tokens(query))
        td = tokens(doc)
        if not q or not td:
            return 0.0
        dl = len(td)
        tf = Counter(td)
        s = 0.0
        for t in q:
            f = tf.get(t, 0)
            if not f:
                continue
            s += self.idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


def jaccard(a: str, b: str) -> float:
    sa, sb = set(tokens(a)), set(tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def run_scorer(name: str, score_fn, pairs_by_target, val_threshold=None):
    """对四组数据打分；frozen 用 LCQMC val 阈值，recalibrated 在目标集上重搜"""
    results = {"run": name, "model_type": name, "base_model": "—", "layers": None,
               "loss": "无训练", "pool": None, "checkpoint": None,
               "ckpt_threshold": val_threshold, "datasets": {}}

    for (dataset, split), rows in pairs_by_target.items():
        labels = [r["label"] for r in rows]
        scores = [score_fn(r["sentence1"], r["sentence2"]) for r in rows]

        best_thr, _, curve = find_best_threshold(scores, labels)
        frozen_thr = val_threshold if val_threshold is not None else best_thr
        frozen = binary_metrics(labels, (np.asarray(scores) >= frozen_thr).astype(int), scores)
        frozen.update({"threshold": round(float(frozen_thr), 4), "n": len(labels),
                       "pos_ratio": round(float(np.mean(labels)), 4)})
        recal = binary_metrics(labels, (np.asarray(scores) >= best_thr).astype(int), scores)
        recal.update({"threshold": round(float(best_thr), 4), "n": len(labels),
                      "pos_ratio": round(float(np.mean(labels)), 4)})

        key = f"{dataset}_{split}"
        results["datasets"][key] = {
            "dataset": dataset, "split": split,
            "label": DATASETS[dataset]["label"], "domain": DATASETS[dataset]["domain"],
            "frozen": frozen, "recalibrated": recal, "threshold_curve": curve,
            "scores": [round(float(s), 6) for s in scores], "labels": labels,
        }
        print(f"  {key:18s} n={len(labels):>6,} | frozen thr={frozen_thr:.3f} "
              f"f1(w)={frozen['f1_weighted']:.4f} f1+={frozen['f1_pos']:.4f} | "
              f"recal thr={best_thr:.3f} f1(w)={recal['f1_weighted']:.4f} f1+={recal['f1_pos']:.4f}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULT_DIR / f"{name}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  → {out}")


def main():
    pairs = {t: load_pairs(*t) for t in TARGETS}

    # BM25：索引建在 LCQMC 训练集的句子上（模拟「先建库，再检索」的线上形态）
    print("构建 BM25 索引（LCQMC train 去重句）...")
    corpus = []
    seen = set()
    for r in load_pairs("lcqmc", "train"):
        for s in (r["sentence1"], r["sentence2"]):
            if s not in seen:
                seen.add(s)
                corpus.append(s)
    print(f"  语料 {len(corpus):,} 句")
    bm25 = BM25(corpus)

    def bm25_pair(a, b):
        return (bm25.score(a, b) + bm25.score(b, a)) / 2

    # 先用 LCQMC val 标定阈值
    val = pairs[("lcqmc", "validation")]
    val_scores = [bm25_pair(r["sentence1"], r["sentence2"]) for r in val]
    val_thr, _, _ = find_best_threshold(val_scores, [r["label"] for r in val])
    print(f"BM25 LCQMC val 阈值 = {val_thr:.3f}")

    print("\n[BM25]")
    run_scorer("bm25", bm25_pair, pairs, val_threshold=val_thr)

    print("\n[Jaccard]")
    val_j = [jaccard(r["sentence1"], r["sentence2"]) for r in val]
    j_thr, _, _ = find_best_threshold(val_j, [r["label"] for r in val])
    run_scorer("jaccard", jaccard, pairs, val_threshold=j_thr)


if __name__ == "__main__":
    main()
