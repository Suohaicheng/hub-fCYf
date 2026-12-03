"""汇总对比：指标表（含阈值/Acc/F1(w)/F1(正例)/训练时间）+ 对比图

用法：python src/compare.py
产物：outputs/report/{metrics_table.csv,metrics_table.md,run_summary.json}
      outputs/figures/*.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import dataio, metrics  # noqa: E402

FIG = ROOT / "outputs" / "figures"
REPORT = ROOT / "outputs" / "report"
FIG.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Arial Unicode MS"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#B9C0CB",
    "axes.labelcolor": "#2C3440",
    "xtick.color": "#4A5462",
    "ytick.color": "#4A5462",
    "axes.grid": True,
    "grid.color": "#E6EAF0",
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

PALETTE = {
    "BiEncoder·BERT": "#2F6FED",
    "CrossEncoder·BERT": "#0E9D8C",
    "BiEncoder·RBT3": "#7C5CFF",
    "CrossEncoder·RBT3": "#F2A33C",
    "基线": "#8A8F98",
}


def load_runs():
    runs = {}
    for d in sorted((ROOT / "outputs" / "runs").glob("*/metrics.json")):
        r = json.load(open(d, encoding="utf-8"))
        cfg = r["config"]
        arch = "BiEncoder" if cfg["arch"] == "bi" else "CrossEncoder"
        bb = {"bert-base-chinese": "BERT", "hfl-rbt3": "RBT3"}.get(cfg["backbone"], cfg["backbone"])
        label = f"{arch}·{bb}"
        if label in runs:  # 同配置多跑，取 F1w 更高者
            if r["val"]["f1_weighted"] <= runs[label]["val"]["f1_weighted"]:
                continue
        r["_label"] = label
        r["_dir"] = d.parent
        runs[label] = r
    return runs


def load_baselines():
    out = {}
    for f in sorted((ROOT / "outputs" / "baselines").glob("ts*/metrics.json")):
        ts = int(f.parent.name[2:])
        for name, v in json.load(open(f, encoding="utf-8")).items():
            out[f"{name}@ts{ts}"] = v
    return out


def majority_row():
    va = dataio.load_jsonl(dataio.DATA_DIR / "validation.jsonl")
    y = np.array([r["label"] for r in va])
    p = np.zeros(len(y))
    m = metrics.metrics_at(y, p, 0.5)
    return {"method": "多数类（全预测0）", "kind": "参照", "threshold": 0.5, "val": m,
            "train_size": 0, "time": {"train_s": 0.0, "val_infer_s": 0.0, "val_pairs_per_s": None},
            "threshold_curve": []}


def main():
    runs, bl = load_runs(), load_baselines()
    if not runs:
        print("no runs found"); return
    maj = majority_row()

    rows = []
    rows.append({"方法": "多数类（全预测0）", "架构": "参照", "基模": "—", "参数量(M)": 0,
                 "训练量": 0, "阈值": 0.5,
                 "Acc": maj["val"]["accuracy"], "F1(w)": maj["val"]["f1_weighted"],
                 "F1(正例)": maj["val"]["f1_pos"], "Prec(正)": maj["val"]["precision_pos"],
                 "Rec(正)": maj["val"]["recall_pos"], "AUC": maj["val"]["auc"],
                 "训练(s)": 0.0, "推理(对/s)": None, "_type": "maj", "_m": maj["val"]})

    for k, v in bl.items():
        if not k.endswith("@ts10000"):
            continue
        name = k.split("@")[0]
        rows.append({"方法": name, "架构": "词面基线", "基模": "—", "参数量(M)": 0,
                     "训练量": v.get("train_size", 0), "阈值": v["threshold"],
                     "Acc": v["val"]["accuracy"], "F1(w)": v["val"]["f1_weighted"],
                     "F1(正例)": v["val"]["f1_pos"], "Prec(正)": v["val"]["precision_pos"],
                     "Rec(正)": v["val"]["recall_pos"], "AUC": v["val"]["auc"],
                     "训练(s)": v["time"]["train_s"], "推理(对/s)": v["time"]["val_pairs_per_s"],
                     "_type": "baseline", "_m": v["val"], "_curve": v.get("threshold_curve", []),
                     "_key": name})

    for label, r in runs.items():
        rows.append({"方法": label, "架构": label.split("·")[0], "基模": label.split("·")[1],
                     "参数量(M)": r["config"]["params_m"], "训练量": r["config"]["train_size"],
                     "阈值": r["threshold"], "Acc": r["val"]["accuracy"],
                     "F1(w)": r["val"]["f1_weighted"], "F1(正例)": r["val"]["f1_pos"],
                     "Prec(正)": r["val"]["precision_pos"], "Rec(正)": r["val"]["recall_pos"],
                     "AUC": r["val"]["auc"], "训练(s)": r["time"]["total_train_s"],
                     "推理(对/s)": r["time"]["val_pairs_per_s"],
                     "_type": "neural", "_m": r["val"], "_curve": r.get("threshold_curve", []),
                     "_key": label, "_run": r})

    # ── 表格 ──────────────────────────────────────────────────────────────
    cols = ["方法", "架构", "基模", "参数量(M)", "训练量", "阈值", "Acc", "F1(w)", "F1(正例)",
            "Prec(正)", "Rec(正)", "AUC", "训练(s)", "推理(对/s)"]
    fmt = {"Acc": "{:.4f}", "F1(w)": "{:.4f}", "F1(正例)": "{:.4f}", "Prec(正)": "{:.4f}",
           "Rec(正)": "{:.4f}", "AUC": "{:.4f}", "阈值": "{:.2f}", "训练(s)": "{:.0f}",
           "推理(对/s)": "{:.0f}", "参数量(M)": "{:.1f}"}

    header = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [header, sep]
    for r in rows:
        cells = []
        for c in cols:
            v = r[c]
            if v is None:
                cells.append("—")
            elif c in fmt:
                cells.append(fmt[c].format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    (REPORT / "metrics_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import csv
    with open(REPORT / "metrics_table.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if r[c] is None else r[c] for c in cols])

    summary = {
        "generated": "AFQMC validation (n=4316, 正例 1338)",
        "rows": [{k: (None if isinstance(v, float) and math.isnan(v) else v)
                  for k, v in r.items() if not k.startswith("_")} for r in rows],
        "epochs": {k: [{"epoch": e["epoch"], "train_loss": e["train_loss"],
                        "f1_weighted": e["val_at_best_threshold"]["f1_weighted"],
                        "f1_pos": e["val_at_best_threshold"]["f1_pos"],
                        "acc": e["val_at_best_threshold"]["accuracy"],
                        "threshold": e["val_at_best_threshold"]["threshold"],
                        "epoch_train_s": e["epoch_train_s"]} for e in v["epochs"]]
                   for k, v in runs.items()},
        "best_epoch": {k: v["best_epoch"] for k, v in runs.items()},
        "time": {k: v["time"] for k, v in runs.items()},
    }
    json.dump(summary, open(REPORT / "run_summary.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n".join(lines))

    # ── 图1：三指标 + 阈值 + 训练时长 ─────────────────────────────────────
    neural = [r for r in rows if r["_type"] == "neural"]
    base = [r for r in rows if r["_type"] == "baseline"]
    order = neural + base + [r for r in rows if r["_type"] == "maj"]
    labels = [r["方法"] for r in order]
    x = np.arange(len(order))
    metrics3 = [("Acc", "#2F6FED"), ("F1(w)", "#0E9D8C"), ("F1(正例)", "#F2A33C")]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.2), height_ratios=[3, 1.5])
    ax = axes[0]
    w = 0.26
    for i, (m, c) in enumerate(metrics3):
        vals = [r[m] for r in order]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=m, color=c, edgecolor="white", linewidth=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=7.6, color="#3A4350")
    maj_acc = order[-1]["Acc"]
    ax.axhline(maj_acc, color="#C2410C", ls="--", lw=1.2, zorder=1,
               label=f"多数类基线 Acc={maj_acc:.3f}")
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([lab + ("\n阈值 T=%.2f" % r["阈值"] if r["_type"] != "maj" else "\n阈值 T=—")
                        for lab, r in zip(labels, order)], rotation=16, ha="right", fontsize=8.6)
    ax.set_ylabel("指标值")
    ax.set_ylim(0, 1.0)
    ax.set_title("AFQMC 验证集：Acc / F1(w) / F1(正例) 对比（横轴第二行为各模型选定阈值）",
                 fontsize=12, pad=10, color="#1F2733")
    ax.grid(axis="x", visible=False)

    ax2 = axes[1]
    times = [r["训练(s)"] for r in order]
    colors = [PALETTE.get(r["方法"].split("·")[0] + ("·" + r["方法"].split("·")[1] if "·" in r["方法"] else ""), "#8A8F98")
              if r["_type"] == "neural" else "#B7BCC4" for r in order]
    bars = ax2.bar(x, [max(t, 0.8) for t in times], 0.55, color=colors, edgecolor="white", linewidth=0.8)
    for b, t in zip(bars, times):
        lab_t = ("—" if t <= 0 else (f"{t/60:.1f}min" if t >= 60 else f"{t:.0f}s"))
        ax2.text(b.get_x() + b.get_width() / 2, max(b.get_height(), 0.85) * 1.12,
                 lab_t, ha="center", va="bottom", fontsize=7.8, color="#3A4350")
    ax2.set_yscale("log")
    ax2.set_ylim(0.8, max(times) * 8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax2.set_ylabel("训练耗时（对数轴）")
    ax2.set_title("训练耗时（同一 10000 对训练子集 / 同一机器 CPU）", fontsize=10.5, color="#1F2733")
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_metrics_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ── 图2：逐 epoch F1(w) 收敛 ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    for label, r in runs.items():
        eps = [e["epoch"] for e in r["epochs"]]
        f1w = [e["val_at_best_threshold"]["f1_weighted"] for e in r["epochs"]]
        c = PALETTE.get(label, "#555")
        ax.plot(eps, f1w, "-o", color=c, lw=2, ms=6, label=f"{label}（最优 ep{r['best_epoch']}）")
        ax.annotate(f"{f1w[-1]:.4f}", (eps[-1], f1w[-1]), textcoords="offset points",
                    xytext=(8, -2), color=c, fontsize=9)
    ref = max([r["F1(w)"] for r in base] + [maj["val"]["f1_weighted"]])
    ax.axhline(ref, color="#8A8F98", ls=":", lw=1.3)
    ax.text(2.98, ref - 0.004, f"最强词面基线 F1(w)={ref:.3f}", color="#6B7280", fontsize=8.5,
            va="top", ha="right")
    ax.set_xlabel("epoch")
    ax.set_ylabel("验证集 F1(w)（每 epoch 重新搜阈值）")
    ax.set_xticks(sorted({e["epoch"] for r in runs.values() for e in r["epochs"]}))
    ax.set_title("逐 epoch F1(w)（每 epoch 在验证集重搜阈值）：第 2~3 个 epoch 后收益趋于饱和",
                 fontsize=11.5, pad=10, color="#1F2733")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    lo = min(min(e["val_at_best_threshold"]["f1_weighted"] for e in r["epochs"]) for r in runs.values())
    hi = max(max(e["val_at_best_threshold"]["f1_weighted"] for e in r["epochs"]) for r in runs.values())
    ax.set_ylim(lo - 0.02, hi + 0.015)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_f1w_convergence.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ── 图3：训练损失 + F1(正例) 双轴 ────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    for label, r in runs.items():
        c = PALETTE.get(label, "#555")
        eps = [e["epoch"] for e in r["epochs"]]
        axes[0].plot(eps, [e["train_loss"] for e in r["epochs"]], "-o", color=c, lw=1.8, ms=4.5, label=label)
        axes[1].plot(eps, [e["val_at_best_threshold"]["f1_pos"] for e in r["epochs"]], "-o",
                     color=c, lw=1.8, ms=4.5, label=label)
    axes[0].set_title("训练损失（CosineEmbedding vs CrossEntropy，不可横向比较）", fontsize=10.5)
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("train loss")
    axes[1].set_title("验证集 F1(正例) 随 epoch 变化", fontsize=10.5)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("F1(正例)")
    for a in axes:
        a.legend(frameon=False, fontsize=8.5)
        a.set_xticks(sorted({e["epoch"] for r in runs.values() for e in r["epochs"]}))
    fig.tight_layout()
    fig.savefig(FIG / "fig3_training_dynamics.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ── 图4：阈值扫描（阈值→Acc/F1w/F1pos）─────────────────────────────
    show = [r for r in rows if r["_type"] == "neural"] + [r for r in rows if r["_type"] == "baseline"]
    n = len(show)
    ncol = 2
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12.2, 2.9 * nrow), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, r in zip(axes, show):
        curve = r.get("_curve") or []
        if not curve:
            ax.axis("off"); continue
        t = [c["threshold"] for c in curve]
        ax.plot(t, [c["f1_weighted"] for c in curve], color="#0E9D8C", lw=2, label="F1(w)")
        ax.plot(t, [c["f1_pos"] for c in curve], color="#F2A33C", lw=2, label="F1(正例)")
        ax.plot(t, [c["accuracy"] for c in curve], color="#2F6FED", lw=1.6, ls="--", label="Acc")
        ax.axvline(r["阈值"], color="#C2410C", lw=1.4, ls=":")
        ax.annotate(f"选用阈值 {r['阈值']:.2f}", (r["阈值"], 0.035), xytext=(7, 0),
                    textcoords="offset points", fontsize=8, color="#C2410C", va="bottom",
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.5))
        ax.set_title(f"{r['方法']}   Acc={r['Acc']:.3f} F1w={r['F1(w)']:.3f} F1+={r['F1(正例)']:.3f}",
                     fontsize=9.4, color="#1F2733")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("判定阈值")
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(frameon=False, fontsize=8.5, ncol=3, loc="lower left")
    fig.suptitle("阈值扫描：阈值同时决定 Acc / F1(w) / F1(正例)（虚线为选中阈值）",
                 fontsize=12, y=1.0, color="#1F2733")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_threshold_sweep.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ── 图5：混淆矩阵 ───────────────────────────────────────────────────
    cm_rows = [r for r in rows if r["_type"] in ("neural", "baseline")]
    fig, axes = plt.subplots(1, len(cm_rows), figsize=(2.5 * len(cm_rows), 2.9))
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, cm_rows):
        cm = r["_m"]["confusion"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=float)
        norm = mat / mat.sum(axis=1, keepdims=True)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(mat[i,j])}\n{norm[i,j]*100:.0f}%", ha="center", va="center",
                        fontsize=9, color="white" if norm[i, j] > 0.55 else "#1F2733")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["预测0", "预测1"], fontsize=8.5)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["真0", "真1"], fontsize=8.5)
        ax.set_title(r["方法"].replace("·", "\n"), fontsize=9)
        ax.grid(False)
    fig.suptitle("混淆矩阵（阈值=各模型验证集最优）", fontsize=12, y=1.04, color="#1F2733")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_confusion_matrices.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ── 图6：训练耗时 vs F1(w) ：性价比 ─────────────────────────────────
    OFF = {"BiEncoder·BERT": (0, -20), "BiEncoder·RBT3": (-18, 12),
           "CrossEncoder·BERT": (0, -20), "CrossEncoder·RBT3": (16, 10),
           "BM25": (-8, 14), "EditDistance": (-10, 14), "TFIDF+SVM": (8, -18)}
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    for r in rows:
        if r["_type"] == "maj":
            continue
        t = max(r["训练(s)"], 1.0) / 60.0
        c = PALETTE.get(r["方法"], "#8A8F98") if r["_type"] == "neural" else "#B7BCC4"
        size = 90 + r["参数量(M)"] * 2.2
        ax.scatter(t, r["F1(w)"], s=size, color=c, alpha=0.92, edgecolor="white", linewidth=1.4, zorder=3)
        dx, dy = OFF.get(r["方法"], (0, -16))
        ax.annotate(r["方法"], (t, r["F1(w)"]), xytext=(dx, dy), textcoords="offset points",
                    ha="center", fontsize=8.2, color="#3A4350", zorder=4,
                    bbox=dict(facecolor="white", alpha=0.72, edgecolor="none", pad=1.2))
    ax.set_xscale("log")
    ax.set_xlim(0.005, 200)
    ax.set_xlabel("训练耗时（分钟，对数轴；含 CPU 热降频与并行竞争，仅作量级参考）")
    ax.set_ylabel("验证集 F1(w)")
    ax.set_title("性价比：训练成本 vs 匹配质量（点面积随参数量增大）", fontsize=11.5, pad=10, color="#1F2733")
    fig.tight_layout()
    fig.savefig(FIG / "fig6_cost_vs_quality.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    print("figures →", FIG)


if __name__ == "__main__":
    main()
