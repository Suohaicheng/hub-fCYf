"""统一评估口径（纯 NumPy 实现，避免 sklearn 与 Intel-Mac 上 MKL/OpenMP 段错误）

指标：Acc / F1(w) / F1(正例) / Precision / Recall / AUC + 混淆矩阵
"""
from __future__ import annotations

import numpy as np


def _auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """秩和法 AUC（处理并列值用平均秩）"""
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    ranks_sorted = p[order]
    i = 0
    r = 1
    while i < len(p):  # 并列值取平均秩
        j = i
        while j + 1 < len(p) and ranks_sorted[j + 1] == ranks_sorted[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
        r += 1
    n_pos = float((y == 1).sum())
    n_neg = float((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def threshold_sweep(y_true, probs, lo=0.05, hi=0.95, step=0.01):
    """在验证集上扫阈值。

    主口径：按 F1(w) 选最优阈值（加权口径对不平衡更稳，Acc 与 F1w 同时报告）；
    同时返回按 F1(正例) 选出的对照阈值，便于观察两类目标下阈值的差异。
    """
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=np.float64)
    curve = []
    for t in np.arange(lo, hi + 1e-9, step):
        m = metrics_at(y, p, float(t))
        curve.append({"threshold": round(float(t), 2), "f1_pos": m["f1_pos"],
                      "f1_weighted": m["f1_weighted"], "accuracy": m["accuracy"]})
    best_w = max(curve, key=lambda c: (c["f1_weighted"], c["accuracy"]))
    best_pos = max(curve, key=lambda c: c["f1_pos"])
    best = {"threshold": best_w["threshold"], "f1_pos": best_w["f1_pos"],
            "f1_weighted": best_w["f1_weighted"], "accuracy": best_w["accuracy"],
            "f1_pos_optimal_threshold": best_pos["threshold"],
            "f1_pos_at_its_own_optimum": best_pos["f1_pos"]}
    return best, curve


def metrics_at(y_true, probs, threshold: float) -> dict:
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=np.float64)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    n = len(y)

    def prf(tp_, fp_, fn_, support):
        prec = tp_ / (tp_ + fp_) if (tp_ + fp_) else 0.0
        rec = tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return prec, rec, f1, support

    prec_pos, rec_pos, f1_pos, sup_pos = prf(tp, fp, fn, int((y == 1).sum()))
    prec_neg, rec_neg, f1_neg, sup_neg = prf(tn, fn, fp, int((y == 0).sum()))
    f1w = (f1_pos * sup_pos + f1_neg * sup_neg) / n if n else 0.0
    prec_w = (prec_pos * sup_pos + prec_neg * sup_neg) / n if n else 0.0
    rec_w = (rec_pos * sup_pos + rec_neg * sup_neg) / n if n else 0.0

    return {
        "threshold": round(float(threshold), 2),
        "accuracy": (tp + tn) / n if n else 0.0,
        "f1_weighted": f1w,
        "f1_pos": f1_pos,
        "precision_pos": prec_pos,
        "recall_pos": rec_pos,
        "precision_weighted": prec_w,
        "recall_weighted": rec_w,
        "auc": _auc(y, p),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "n": n,
    }
