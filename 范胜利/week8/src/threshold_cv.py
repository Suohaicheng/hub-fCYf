"""阈值交叉验证：量化"在验证集上调阈值"的乐观偏差

问题：所有模型都在同一个验证集（4,316 对）上选阈值并报告指标，阈值本身是拟合出来的，
      报告的 F1(w)/F1(正例) 会偏乐观，对阈值敏感的模型（如 BiEncoder）偏差更大。
做法：把验证集分成 K 折；每次用 K-1 折选阈值、在剩下 1 折上评估，汇总为 out-of-fold 指标。
      这才是「部署到新数据」能拿到的无偏估计。

产物：outputs/report/threshold_cv.json
      outputs/report/threshold_cv.md
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import dataio, metrics  # noqa: E402


def cv_eval(y, probs, k: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    oof_metrics, ths = [], []
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        best, _ = metrics.threshold_sweep(y[tr], probs[tr])
        th = best["threshold"]
        m = metrics.metrics_at(y[te], probs[te], th)
        oof_metrics.append(m)
        ths.append(th)
    agg = {key: float(np.mean([m[key] for m in oof_metrics]))
           for key in ("accuracy", "f1_weighted", "f1_pos", "precision_pos", "recall_pos", "auc")}
    agg["threshold_mean"] = float(np.mean(ths))
    agg["threshold_std"] = float(np.std(ths))
    agg["thresholds"] = [round(t, 2) for t in ths]
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    va = dataio.load_jsonl(dataio.DATA_DIR / "validation.jsonl")
    y = np.array([r["label"] for r in va])
    out, rows = {}, []

    for d in sorted((ROOT / "outputs" / "runs").glob("*/val_preds.csv")):
        recs = list(csv.DictReader(open(d, encoding="utf-8")))
        probs = np.array([float(r["prob"]) for r in recs])
        res = json.load(open(d.parent / "metrics.json", encoding="utf-8"))
        label = ("BiEncoder" if res["config"]["arch"] == "bi" else "CrossEncoder") + "·" + \
                {"bert-base-chinese": "BERT", "hfl-rbt3": "RBT3"}.get(res["config"]["backbone"], "?")
        cv = cv_eval(y, probs, args.k)
        out[label] = {"kind": "neural", "in_sample": res["val"], "cv": cv, "run_id": d.parent.name}
        rows.append((label, res["val"], cv))

    for f in sorted((ROOT / "outputs" / "baselines").glob("ts10000/*.npz")):
        z = np.load(f)
        meta = json.load(open(f.parent / "metrics.json", encoding="utf-8"))
        for name in z.files:
            cv = cv_eval(y, z[name], args.k)
            out[name] = {"kind": "baseline", "in_sample": meta[name]["val"], "cv": cv,
                         "run_id": f"baselines/{f.parent.name}"}
            rows.append((name, meta[name]["val"], cv))

    (ROOT / "outputs" / "report" / "threshold_cv.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# 阈值交叉验证（{args.k} 折，out-of-fold）", "",
             "同一验证集上调阈值再原样报告会偏乐观；下表给出「调阈值」与「评估」分离后的无偏估计。", "",
             "| 方法 | 阈值(折内均值±std) | Acc | F1(w) | F1(正例) | 阈值调参带来的乐观偏差(F1w) |",
             "|---|---|---|---|---|---|"]
    for label, ins, cv in rows:
        gap = ins["f1_weighted"] - cv["f1_weighted"]
        lines.append(
            f"| {label} | {cv['threshold_mean']:.2f}±{cv['threshold_std']:.2f} | {cv['accuracy']:.4f} | "
            f"{cv['f1_weighted']:.4f} | {cv['f1_pos']:.4f} | {gap:+.4f} |")
    (ROOT / "outputs" / "report" / "threshold_cv.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
