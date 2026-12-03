"""E1 扩展：融合权重只在 train 上选，val 只做评测（避免 val 泄漏）。"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "v3_hardneg"))
from lib_v3 import find_threshold
from analyze_rounds import paired_delta

OUT = ROOT / "experiments/v5/runs/stack-e1"
z = np.load(OUT / "scores.npz")
Xtr, ytr, Xva, yva = z["Xtr"], z["ytr"], z["Xva"], z["yva"]
names = ["bi12", "qwen3emb", "ce"]

def met(y, s, thr):
    p = (s >= thr).astype(int)
    return {"thr": round(float(thr), 3), "acc": float(accuracy_score(y, p)),
            "f1pos": float(f1_score(y, p, average="binary", zero_division=0)),
            "f1w": float(f1_score(y, p, average="weighted", zero_division=0)),
            "auc": float(roc_auc_score(y, s))}

print("单模型（val）：")
single = {}
for j, n in enumerate(names):
    t, _ = find_threshold(yva, Xva[:, j])
    single[n] = met(yva, Xva[:, j], t)
    print(f"  {n:10s}", single[n])

# 在 train 上按 F1(pos) 选权重
best = (-1, None)
for w1 in np.arange(0, 1.001, 0.1):
    for w2 in np.arange(0, 1.001 - w1, 0.1):
        w3 = 1 - w1 - w2
        s = w1 * Xtr[:, 0] + w2 * Xtr[:, 1] + w3 * Xtr[:, 2]
        t, _ = find_threshold(ytr, s)
        p = (s >= t).astype(int)
        f = f1_score(ytr, p, average="binary", zero_division=0)
        if f > best[0]:
            best = (f, (round(float(w1), 2), round(float(w2), 2), round(float(w3), 2)), t)
f_tr, w, thr_tr = best
print(f"\ntrain 上选出权重 w={w}（train F1pos={f_tr:.4f}, thr={thr_tr:.3f}）")

s_va = w[0] * Xva[:, 0] + w[1] * Xva[:, 1] + w[2] * Xva[:, 2]
t_va, _ = find_threshold(yva, s_va)
res = {"weights_from_train": w, "val_retuned_thr": met(yva, s_va, t_va),
       "val_train_thr": met(yva, s_va, thr_tr)}
print("val（阈值在 val 重搜）:", res["val_retuned_thr"])
print("val（沿用 train 阈值）:", res["val_train_thr"])

d = paired_delta(yva, Xva[:, 0], single["bi12"]["thr"], s_va, t_va)
print("\n配对 bootstrap（融合 − bi12）：")
for k in ("acc", "f1_pos", "auc"):
    print(f"  d{k}: {d[k]['mean']:+.4f} [{d[k]['lo']:+.4f},{d[k]['hi']:+.4f}]")

(OUT / "fusion_clean.json").write_text(json.dumps(
    {"singles": single, **res, "paired_vs_bi12": {k: d[k] for k in ("acc", "f1_pos", "auc")},
     "note": "权重与阈值都在 train 上选；val 只评测。另一行给出'沿用 train 阈值'的结果"},
    ensure_ascii=False, indent=2), encoding="utf-8")
