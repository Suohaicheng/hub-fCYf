"""E5：困难子集评测。目的：让模型间差异在"难样本"上放大，便于下结论。

hard 定义（可复现）：用 12 层模型在 val 上的分数，取 |s - thr| <= 0.10 的样本（近阈值）；
另给一个"模型分歧"子集：三个模型二值预测不一致的样本。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "v3_hardneg"))
from lib_v3 import find_threshold

SC = ROOT / "experiments/v2/runs/analysis/scores"
OUT = ROOT / "experiments/v5/runs/hard-subset"
OUT.mkdir(parents=True, exist_ok=True)

def load(name):
    z = np.load(SC / f"{name}.npz")
    return z["scores"], z["labels"]

models = {
    "Bi12 (0.7187)": "BiEncoder_12L_3ep",
    "CE3 (0.6752)": "CrossEncoder_3ep_seed42",
    "Bi4 (0.6682)": "BiEncoder_cosine_3ep",
}
data = {k: load(v) for k, v in models.items()}
y = data["Bi12 (0.7187)"][1]

# Qwen3-Emb（另一套文件）
zq = np.load(ROOT / "experiments/v4/runs/qwen3embed/sims.npz")
data["Qwen3Emb (0.6997)"] = (zq["sims"], zq["labels"])

def met(yy, s, thr):
    p = (s >= thr).astype(int)
    return {"acc": float(accuracy_score(yy, p)),
            "f1pos": float(f1_score(yy, p, average="binary", zero_division=0)),
            "auc": float(roc_auc_score(yy, s)) if len(set(yy.tolist())) > 1 else float("nan"),
            "n": int(len(yy))}

# 阈值
thr = {k: find_threshold(y, v[0])[0] for k, v in data.items()}

# hard 子集：12L 近阈值 ±0.10
s12 = data["Bi12 (0.7187)"][0]
hard = np.abs(s12 - thr["Bi12 (0.7187)"]) <= 0.10
# 分歧子集：二值预测不一致
preds = np.stack([(v[0] >= thr[k]).astype(int) for k, v in data.items()])
disagree = preds.min(0) != preds.max(0)

rows = []
for k, (s, yy) in data.items():
    full = met(yy, s, thr[k])
    h = met(yy[hard], s[hard], thr[k]) if hard.sum() else None
    d = met(yy[disagree], s[disagree], thr[k]) if disagree.sum() else None
    rows.append({"model": k, "thr": round(float(thr[k]), 3), "full": full, "hard": h, "disagree": d})

print(f"val n={len(y)}  hard(近阈值±0.10)={int(hard.sum())}  分歧={int(disagree.sum())}")
print(f"{'模型':18s} {'全量ACC':>8s} {'hardACC':>8s} {'分歧ACC':>8s} | {'全量F1p':>8s} {'hardF1p':>8s}")
for r in rows:
    f, h, d = r["full"], r["hard"], r["disagree"]
    print(f'{r["model"]:18s} {f["acc"]:8.4f} {h["acc"]:8.4f} {d["acc"]:8.4f} | {f["f1pos"]:8.4f} {h["f1pos"]:8.4f}')

(OUT / "hard_subset.json").write_text(json.dumps({
    "definition": "hard = |s_bi12 - thr_bi12| <= 0.10; disagree = 四个模型二值预测不一致",
    "n_val": int(len(y)), "n_hard": int(hard.sum()), "n_disagree": int(disagree.sum()),
    "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"-> {OUT}")
