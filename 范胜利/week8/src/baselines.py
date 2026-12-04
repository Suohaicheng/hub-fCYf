"""词面基线：BM25 / 编辑距离 / TF-IDF+SVM（AFQMC）

用法：
  python src/baselines.py --train_size 0      # 0 = 全量训练集
  python src/baselines.py --train_size 10000  # 与神经模型同子集（同口径对照）

产物：outputs/baselines/ts<N>/{metrics.json, val_probs.npz}
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import dataio, metrics  # noqa: E402

CJK = re.compile(r"[\u4e00-\u9fff]")


def tok_char(s: str) -> list[str]:
    return CJK.findall(s)


def build_idf(rows) -> tuple[dict, float]:
    """用训练集两侧句子的字符文档频率估计 idf（BM25 的统计底座）"""
    df, n, tot = Counter(), 0, 0
    for r in rows:
        for s in (r["sentence1"], r["sentence2"]):
            t = tok_char(s)
            df.update(set(t))
            n += 1
            tot += len(t)
    idf = {k: math.log(1 + (n - c + 0.5) / (c + 0.5)) for k, c in df.items()}
    return idf, tot / max(n, 1)


def bm25_pair(s1: str, s2: str, idf: dict, avgdl: float, k1=1.5, b=0.75) -> float:
    """把 s1 当文档、s2 当查询，算 BM25 分并按查询 idf 总和归一化到 [0,1]"""
    d, q = tok_char(s1), tok_char(s2)
    if not d or not q:
        return 0.0
    tfd, dl = Counter(d), len(d)
    s = 0.0
    for t, f in Counter(q).items():
        if t not in idf:
            continue
        tf = tfd.get(t, 0)
        s += idf[t] * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
    denom = sum(idf.get(t, 0.0) for t in q) or 1.0
    return s / denom


def edit_sim(a: str, b: str) -> float:
    """1 - 归一化字符编辑距离"""
    if not a or not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return 1.0 - prev[-1] / max(len(a), len(b))


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def pack(name, kind, trainable, train_size, probs, y_va, curve, t_train, t_inf, n_eval):
    best, _ = metrics.threshold_sweep(y_va, probs)
    m = metrics.metrics_at(y_va, probs, best["threshold"])
    return {
        "method": name, "kind": kind, "trainable": trainable, "train_size": train_size,
        "threshold": best["threshold"], "val": m, "val_at_0.5": metrics.metrics_at(y_va, probs, 0.5),
        "threshold_curve": curve,
        "time": {"train_s": round(t_train, 1), "val_infer_s": round(t_inf, 2),
                 "val_pairs_per_s": round(n_eval / max(t_inf, 1e-9), 1)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_size", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tr = dataio.load_jsonl(dataio.DATA_DIR / "train.jsonl")
    va = dataio.load_jsonl(dataio.DATA_DIR / "validation.jsonl")
    tr_u = dataio.stratified_subset(tr, args.train_size, seed=args.seed) if args.train_size else tr
    y_va = np.array([r["label"] for r in va])
    out = ROOT / "outputs" / "baselines" / f"ts{len(tr_u)}"
    out.mkdir(parents=True, exist_ok=True)

    results, probs_store = {}, {}

    # 1) BM25
    t0 = time.time()
    idf, avgdl = build_idf(tr_u)
    t_idx = time.time() - t0
    t0 = time.time()
    raw = np.array([bm25_pair(r["sentence1"], r["sentence2"], idf, avgdl) for r in va])
    t_inf = time.time() - t0
    p = minmax(raw)
    best, curve = metrics.threshold_sweep(y_va, p)
    results["BM25"] = pack("BM25", "词面基线（无训练）", False, len(tr_u), p, y_va, curve, t_idx, t_inf, len(va))
    probs_store["BM25"] = p
    print(f"BM25      T={best['threshold']:.2f} Acc={results['BM25']['val']['accuracy']:.4f} "
          f"F1w={results['BM25']['val']['f1_weighted']:.4f} F1pos={results['BM25']['val']['f1_pos']:.4f}")

    # 2) 编辑距离
    t0 = time.time()
    p = np.array([edit_sim(r["sentence1"], r["sentence2"]) for r in va])
    t_inf = time.time() - t0
    best, curve = metrics.threshold_sweep(y_va, p)
    results["EditDistance"] = pack("EditDistance", "词面基线（无训练）", False, 0, p, y_va, curve, 0.0, t_inf, len(va))
    probs_store["EditDistance"] = p
    print(f"EditDist  T={best['threshold']:.2f} Acc={results['EditDistance']['val']['accuracy']:.4f} "
          f"F1w={results['EditDistance']['val']['f1_weighted']:.4f} F1pos={results['EditDistance']['val']['f1_pos']:.4f}")

    # 3) TF-IDF(字符 1-2gram) + LinearSVC（Platt 校准出概率）
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV

    def prep(rows):
        return [r["sentence1"] + " ||| " + r["sentence2"] for r in rows]

    t0 = time.time()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 2), min_df=2, max_features=200000)
    Xtr = vec.fit_transform(prep(tr_u))
    Xva = vec.transform(prep(va))
    clf = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=2)
    clf.fit(Xtr, np.array([r["label"] for r in tr_u]))
    t_train = time.time() - t0
    t0 = time.time()
    p = clf.predict_proba(Xva)[:, 1]
    t_inf = time.time() - t0
    best, curve = metrics.threshold_sweep(y_va, p)
    results["TFIDF+SVM"] = pack("TF-IDF(1-2gram)+LinearSVC", "词面基线（有训练）", True, len(tr_u),
                                p, y_va, curve, t_train, t_inf, len(va))
    probs_store["TFIDF+SVM"] = p
    print(f"TFIDF+SVM T={best['threshold']:.2f} Acc={results['TFIDF+SVM']['val']['accuracy']:.4f} "
          f"F1w={results['TFIDF+SVM']['val']['f1_weighted']:.4f} F1pos={results['TFIDF+SVM']['val']['f1_pos']:.4f}")

    json.dump(results, open(out / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    np.savez(out / "val_probs.npz", **probs_store)
    print("saved →", out)


if __name__ == "__main__":
    main()
