"""补充图：数据分布（fig0）与各模型分数分布（fig7）

用法：python src/figs_extra.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import dataio  # noqa: E402

FIG = ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": ["Arial Unicode MS"], "axes.unicode_minus": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#B9C0CB", "axes.labelcolor": "#2C3440",
    "xtick.color": "#4A5462", "ytick.color": "#4A5462",
    "axes.grid": True, "grid.color": "#E6EAF0", "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
})

PALETTE = {"BiEncoder·BERT": "#2F6FED", "CrossEncoder·BERT": "#0E9D8C",
           "BiEncoder·RBT3": "#7C5CFF", "CrossEncoder·RBT3": "#F2A33C"}


def fig_dataset():
    tr = dataio.load_jsonl(dataio.DATA_DIR / "train.jsonl")
    va = dataio.load_jsonl(dataio.DATA_DIR / "validation.jsonl")
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8))

    ax = axes[0]
    splits = ["train", "validation"]
    pos = [sum(r["label"] for r in tr), sum(r["label"] for r in va)]
    neg = [len(tr) - pos[0], len(va) - pos[1]]
    x = np.arange(2)
    ax.bar(x, neg, 0.5, color="#9AA4B2", label="不匹配 (0)")
    ax.bar(x, pos, 0.5, bottom=neg, color="#F2A33C", label="匹配 (1)")
    for i in range(2):
        tot = pos[i] + neg[i]
        ax.text(i, tot * 1.02, f"{tot:,}\n正例 {pos[i]/tot*100:.1f}%", ha="center", va="bottom", fontsize=8.6)
    ax.set_xticks(x); ax.set_xticklabels(["train", "validation"])
    ax.set_ylim(0, 42000); ax.set_ylabel("句对数量")
    ax.set_title("标签分布：负例约 69%，必须看 F1(正例)", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax = axes[1]
    L = [len(r["sentence1"]) + len(r["sentence2"]) for r in tr + va]
    ax.hist(L, bins=range(0, 120, 4), color="#2F6FED", alpha=0.85, edgecolor="white")
    ax.axvline(np.percentile(L, 95), color="#C2410C", ls="--", lw=1.4)
    ax.text(np.percentile(L, 95) + 2, ax.get_ylim()[1] * 0.82,
            f"P95={np.percentile(L,95):.0f} 字", color="#C2410C", fontsize=8.6)
    ax.set_xlim(0, 110)
    ax.set_xlabel("句对总字数")
    ax.set_ylabel("句对数量")
    ax.set_title("句对长度：单句 mean≈13 字，32 token 足够", fontsize=10.5)

    ax = axes[2]
    s1 = {r["sentence1"] for r in tr}
    s2 = {r["sentence2"] for r in tr}
    both = len(s1 & s2)
    ax.bar(["train 唯一句1", "train 唯一句2", "两者共同"], [len(s1), len(s2), both],
           color=["#2F6FED", "#0E9D8C", "#F2A33C"], width=0.55)
    for i, v in enumerate([len(s1), len(s2), both]):
        ax.text(i, v * 1.02, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(len(s1), len(s2)) * 1.15)
    ax.set_title("两侧句式不同（蚂蚁问句 vs 用户问句）", fontsize=10.5)
    ax.set_ylabel("去重句子数")
    fig.tight_layout()
    fig.savefig(FIG / "fig0_dataset.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_score_dist():
    runs = []
    for d in sorted((ROOT / "outputs" / "runs").glob("*/val_preds.csv")):
        meta = json.load(open(d.parent / "metrics.json", encoding="utf-8"))
        cfg = meta["config"]
        label = ("BiEncoder" if cfg["arch"] == "bi" else "CrossEncoder") + "·" + \
                {"bert-base-chinese": "BERT", "hfl-rbt3": "RBT3"}.get(cfg["backbone"], "?")
        recs = list(csv.DictReader(open(d, encoding="utf-8")))
        runs.append((label, np.array([float(r["prob"]) for r in recs]),
                     np.array([int(r["label"]) for r in recs]), meta["threshold"], meta["val"]))
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(3.5 * len(runs), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, p, y, th, m) in zip(axes, runs):
        bins = np.linspace(0, 1, 41)
        ax.hist(p[y == 0], bins=bins, color="#9AA4B2", alpha=0.8, label="不匹配", density=True)
        ax.hist(p[y == 1], bins=bins, color="#F2A33C", alpha=0.75, label="匹配", density=True)
        ax.axvline(th, color="#C2410C", ls="--", lw=1.5)
        ax.text(th, ax.get_ylim()[1] * 0.92, f"T={th:.2f}", color="#C2410C", fontsize=8.4,
                ha="center", va="top")
        ax.set_title(f"{label}\nAcc={m['accuracy']:.3f} F1w={m['f1_weighted']:.3f} "
                     f"AUC={m['auc']:.3f}", fontsize=9)
        ax.set_xlabel("P(匹配)")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("密度")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("匹配概率分布：两类可分性与阈值位置", fontsize=11.5, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_score_distribution.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_dataset()
    fig_score_dist()
    print("figures →", FIG)
