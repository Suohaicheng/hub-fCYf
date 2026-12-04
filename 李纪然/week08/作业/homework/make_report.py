"""
把 outputs/results/*.json + outputs/logs/*_train.json 汇总成报告用的表格与图

输出：
  outputs/figures/training_curves.png    训练曲线（Bi / Cross 分面）
  outputs/figures/in_domain_test.png     LCQMC test 上 9 个方法的三指标
  outputs/figures/score_distribution.png 最优 Bi / Cross 的正负样本分数分布
  outputs/figures/threshold_drift.png    阈值漂移热力图（7 个模型 × 4 组数据）
  outputs/figures/threshold_curve.png    F1(w) 随阈值变化
  outputs/figures/base_model_effect.png  同一架构换基模的差异
  RESULTS.md                             自动生成的表格（README 引用它）
  outputs/summary.json                   机器可读汇总

用法：python make_report.py
"""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.paths import FIGURE_DIR, LOG_DIR, MODELS, RESULT_DIR

RUN_ORDER = [
    "bi_bert_cosine", "bi_roberta_cosine", "bi_macbert_cosine", "bi_bert_triplet",
    "cross_bert", "cross_roberta", "cross_macbert",
    "bm25", "jaccard",
]
PRETTY = {
    "bi_bert_cosine": "Bi·BERT·Cos", "bi_roberta_cosine": "Bi·RoBERTa·Cos",
    "bi_macbert_cosine": "Bi·MacBERT·Cos", "bi_bert_triplet": "Bi·BERT·Trip",
    "cross_bert": "Cross·BERT", "cross_roberta": "Cross·RoBERTa",
    "cross_macbert": "Cross·MacBERT", "bm25": "BM25", "jaccard": "Jaccard",
}
DATASET_ORDER = ["lcqmc_validation", "lcqmc_test", "bq_validation", "afqmc_validation"]
DATASET_LABEL = {
    "lcqmc_validation": "LCQMC val",
    "lcqmc_test": "LCQMC test",
    "bq_validation": "BQ val（域外）",
    "afqmc_validation": "AFQMC val（域外）",
}
COLORS = {
    "bi_bert_cosine": "#2f6fed", "bi_roberta_cosine": "#1fa187",
    "bi_macbert_cosine": "#8b5cf6", "bi_bert_triplet": "#60a5fa",
    "cross_bert": "#f97316", "cross_roberta": "#ef4444", "cross_macbert": "#d946ef",
    "bm25": "#64748b", "jaccard": "#94a3b8",
}


def setup_font():
    from matplotlib import font_manager
    for name in ["Arial Unicode MS", "Songti SC", "PingFang HK", "Hiragino Sans GB",
                 "Heiti TC", "STHeiti"]:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
        except Exception:
            continue
    print("[warn] 没找到中文字体，图中中文可能显示为方块")
    return None


def load_results():
    out = {}
    for p in sorted(RESULT_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "datasets" in d:
            out[d["run"]] = d
    return out


def load_logs():
    out = {}
    for p in sorted(LOG_DIR.glob("*_train.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        out[d.get("run", p.stem.replace("_train", ""))] = d
    return out


def ordered_runs(results):
    runs = [r for r in RUN_ORDER if r in results]
    runs += [r for r in results if r not in RUN_ORDER]
    return runs


def fmt(x, nd=4):
    if x is None:
        return "—"
    try:
        if np.isnan(x):
            return "—"
    except TypeError:
        return str(x)
    return f"{float(x):.{nd}f}"


# ── 图 1：训练曲线 ────────────────────────────────────────────────────────

def plot_training_curves(logs):
    runs_bi = [r for r in ("bi_bert_cosine", "bi_roberta_cosine", "bi_macbert_cosine",
                           "bi_bert_triplet") if r in logs]
    runs_cross = [r for r in ("cross_bert", "cross_roberta", "cross_macbert") if r in logs]
    if not runs_bi and not runs_cross:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, runs, title in [(axes[0], runs_bi, "BiEncoder（val F1 weighted）"),
                            (axes[1], runs_cross, "CrossEncoder（val F1 weighted）")]:
        for r in runs:
            ep = logs[r].get("epochs", [])
            if not ep:
                continue
            xs = [e["epoch"] for e in ep]
            ys = [e["val_f1_weighted"] for e in ep]
            ax.plot(xs, ys, marker="o", label=PRETTY.get(r, r),
                    color=COLORS.get(r), linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_xticks([1, 2, 3])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("F1(weighted)")
    fig.suptitle("LCQMC 训练过程：每 epoch 在 LCQMC val（8,802 对）上重标阈值后评估", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "training_curves.png", dpi=160)
    plt.close(fig)


# ── 图 2：LCQMC test 三指标对比 ──────────────────────────────────────────

def plot_in_domain(results, runs):
    rows = [(r, results[r]["datasets"]["lcqmc_test"]["frozen"]) for r in runs
            if "lcqmc_test" in results[r]["datasets"]]
    if not rows:
        return
    labels = [PRETTY.get(r, r) for r, _ in rows]
    x = np.arange(len(rows))
    w = 0.26
    metrics = [("accuracy", "Acc", "#93c5fd"),
               ("f1_weighted", "F1(weighted)", "#2563eb"),
               ("f1_pos", "F1(正例)", "#f59e0b")]

    fig, ax = plt.subplots(figsize=(13, 5.2))
    for i, (key, name, color) in enumerate(metrics):
        vals = [m[key] for _, m in rows]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=name, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ymin = max(0.0, min(min(m[k] for _, m in rows) for k, _, _ in metrics) - 0.06)
    ymax = min(1.0, max(max(m[k] for _, m in rows) for k, _, _ in metrics) + 0.05)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("分数")
    ax.set_title("LCQMC test（12,500 对）：阈值取训练时标定值（Bi=cos 阈值，Cross=argmax 0.5）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "in_domain_test.png", dpi=160)
    plt.close(fig)


# ── 图 3：分数分布 ────────────────────────────────────────────────────────

def plot_scores(results, runs):
    pick = []
    for run in ("bi_bert_cosine", "bi_roberta_cosine", "bi_macbert_cosine"):
        if run in results:
            pick.append(run)
    best_bi = max(pick, key=lambda r: results[r]["datasets"]["lcqmc_test"]["frozen"]["f1_weighted"],
                  default=None) if pick else None
    cross = [r for r in ("cross_bert", "cross_roberta", "cross_macbert") if r in results]
    best_cross = max(cross, key=lambda r: results[r]["datasets"]["lcqmc_test"]["frozen"]["f1_weighted"],
                     default=None) if cross else None

    pairs = [(best_bi, "BiEncoder（余弦相似度）"), (best_cross, "CrossEncoder（P(相似)）")]
    pairs = [(r, t) for r, t in pairs if r]
    if not pairs:
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.4 * len(pairs), 4.2), squeeze=False)
    for ax, (run, title) in zip(axes[0], pairs):
        d = results[run]["datasets"]["lcqmc_test"]
        scores = np.array(d["scores"])
        labels = np.array(d["labels"])
        thr = d["frozen"]["threshold"]
        bins = np.linspace(0, 1, 45)
        ax.hist(scores[labels == 1], bins=bins, alpha=0.6, label="正例", color="#2563eb", density=True)
        ax.hist(scores[labels == 0], bins=bins, alpha=0.6, label="负例", color="#f59e0b", density=True)
        ax.axvline(thr, color="#ef4444", linestyle="--", linewidth=1.8,
                   label=f"阈值 {thr:.3f}")
        ax.set_title(f"{PRETTY.get(run, run)} · LCQMC test")
        ax.set_xlabel("score")
        ax.set_ylabel("density")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
    fig.suptitle("正负样本分数分布：重叠区就是「阈值能救」的部分", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "score_distribution.png", dpi=160)
    plt.close(fig)


# ── 图 4：阈值漂移热力图 ─────────────────────────────────────────────────

def plot_threshold_drift(results, runs):
    neural = [r for r in runs if results[r].get("model_type") in ("biencoder", "crossencoder")]
    if not neural:
        return
    mat = np.full((len(neural), len(DATASET_ORDER)), np.nan)
    for i, r in enumerate(neural):
        for j, d in enumerate(DATASET_ORDER):
            if d in results[r]["datasets"]:
                mat[i, j] = results[r]["datasets"][d]["recalibrated"]["threshold"]

    fig, ax = plt.subplots(figsize=(8.6, 0.55 * len(neural) + 2.2))
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0.3, vmax=1.0)
    ax.set_xticks(np.arange(len(DATASET_ORDER)))
    ax.set_xticklabels([DATASET_LABEL[d] for d in DATASET_ORDER], fontsize=9)
    ax.set_yticks(np.arange(len(neural)))
    ax.set_yticklabels([PRETTY.get(r, r) for r in neural], fontsize=9)
    for i in range(len(neural)):
        for j in range(len(DATASET_ORDER)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("换数据集后重新标定的最优阈值（同一模型，切点漂移）")
    fig.colorbar(im, ax=ax, label="阈值")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "threshold_drift.png", dpi=160)
    plt.close(fig)


# ── 图 5：阈值-指标曲线 ──────────────────────────────────────────────────

def plot_threshold_curve(results, runs):
    picks = [r for r in ("bi_bert_cosine", "bi_roberta_cosine", "bi_macbert_cosine",
                         "bi_bert_triplet", "cross_bert", "cross_roberta", "cross_macbert")
             if r in results]
    if not picks:
        return
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for r in picks:
        curve = results[r]["datasets"]["lcqmc_test"].get("threshold_curve") or []
        if not curve:
            continue
        xs = [c[0] for c in curve]
        ys = [c[1] for c in curve]
        ax.plot(xs, ys, label=PRETTY.get(r, r), color=COLORS.get(r), linewidth=1.8)
    ax.set_xlabel("阈值")
    ax.set_ylabel("F1(weighted) · LCQMC test")
    ax.set_title("同一份 test，不同阈值下的 F1：阈值是最便宜也最容易被忽略的超参")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "threshold_curve.png", dpi=160)
    plt.close(fig)


# ── 图 6：换基模的收益 ───────────────────────────────────────────────────

def plot_base_model_effect(results):
    bases = ["bert", "roberta", "macbert"]
    series = {
        "BiEncoder·Cos": [results.get(f"bi_{b}_cosine") for b in bases],
        "CrossEncoder": [results.get(f"cross_{b}") for b in bases],
    }
    if not any(x for v in series.values() for x in v):
        return
    x = np.arange(len(bases))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for i, (name, items) in enumerate(series.items()):
        vals = [it["datasets"]["lcqmc_test"]["frozen"]["f1_weighted"] if it else 0 for it in items]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, label=name,
                      color=["#2563eb", "#f97316"][i])
        for b, v in zip(bars, vals):
            if v:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}",
                        ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["BERT-base", "RoBERTa-wwm-ext", "MacBERT"], fontsize=9)
    ax.set_ylabel("F1(weighted) · LCQMC test")
    ax.set_ylim(0.6, 0.85)
    ax.set_title("同结构、同数据、同超参，只换预训练权重")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "base_model_effect.png", dpi=160)
    plt.close(fig)


# ── RESULTS.md ───────────────────────────────────────────────────────────

def build_markdown(results, logs, runs):
    L = []
    L.append("# 实验结果（make_report.py 自动生成）\n")
    L.append("> 指标口径：Acc / F1(weighted) / F1(正例)；阈值在 LCQMC val 上标定，"
             "Bi 用余弦阈值、Cross 用 argmax(0.5)。\n"
             "> Cross 若同样用「val 标定阈值」迁移（与 Bi 完全对称），见 [docs/THRESHOLD_TRANSFER.md](docs/THRESHOLD_TRANSFER.md)。\n")

    L.append("## 表 1 · 训练域（LCQMC）\n")
    L.append("| 方法 | 基模 | 参数量 | 训练耗时 | 阈值 | val Acc | val F1(w) | test Acc | test F1(w) | test F1(+) | test AUC |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        d = results[r]
        val = d["datasets"].get("lcqmc_validation", {}).get("frozen", {})
        test = d["datasets"].get("lcqmc_test", {}).get("frozen", {})
        lg = logs.get(r, {})
        params = lg.get("config", {}).get("params") or lg.get("summary", {}).get("params")
        secs = lg.get("summary", {}).get("total_train_s")
        train_s = f"{secs/60:.0f} min" if secs else ("—" if d.get("model_type") not in
                                                     ("biencoder", "crossencoder") else "—")
        thr = d.get("ckpt_threshold")
        if d.get("model_type") == "crossencoder":
            thr_s = "argmax"
        elif thr is None:
            thr_s = "—"
        else:
            thr_s = f"{thr:.3f}"
        params_s = f"{params/1e6:.1f}M" if params else "—"
        L.append(f"| {PRETTY.get(r, r)} | {d.get('base_model','—')} | "
                 f"{params_s} | {train_s} | {thr_s} | "
                 f"{fmt(val.get('accuracy'))} | {fmt(val.get('f1_weighted'))} | "
                 f"{fmt(test.get('accuracy'))} | {fmt(test.get('f1_weighted'))} | "
                 f"{fmt(test.get('f1_pos'))} | {fmt(test.get('auc'))} |")

    L.append("\n## 表 2 · 域外评测：冻结阈值 vs 重新标定\n")
    L.append("| 方法 | 数据 | 冻结阈值 F1(w) | 冻结 F1(+) | 重标阈值 | 重标 F1(w) | 重标 F1(+) | 阈值漂移 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        for key in ("bq_validation", "afqmc_validation"):
            if key not in results[r]["datasets"]:
                continue
            d = results[r]["datasets"][key]
            f, rc = d["frozen"], d["recalibrated"]
            drift = (rc["threshold"] - f["threshold"]) if f["threshold"] is not None else None
            L.append(f"| {PRETTY.get(r, r)} | {DATASET_LABEL[key]} | {fmt(f['f1_weighted'])} | "
                     f"{fmt(f['f1_pos'])} | {rc['threshold']:.3f} | {fmt(rc['f1_weighted'])} | "
                     f"{fmt(rc['f1_pos'])} | {drift:+.3f} |")

    L.append("\n## 表 3 · 各模型的阈值漂移（重标最优阈值）\n")
    L.append("| 方法 | " + " | ".join(DATASET_LABEL[d] for d in DATASET_ORDER) + " |")
    L.append("|---|" + "---:|" * len(DATASET_ORDER))
    for r in runs:
        cells = []
        for d in DATASET_ORDER:
            if d in results[r]["datasets"]:
                cells.append(f"{results[r]['datasets'][d]['recalibrated']['threshold']:.3f}")
            else:
                cells.append("—")
        L.append(f"| {PRETTY.get(r, r)} | " + " | ".join(cells) + " |")

    L.append("\n## 图\n")
    for name, cap in [
        ("training_curves.png", "训练曲线（每 epoch 在 LCQMC val 上重标阈值）"),
        ("in_domain_test.png", "LCQMC test 三指标对比"),
        ("score_distribution.png", "最优 Bi / Cross 的正负分数分布"),
        ("threshold_drift.png", "阈值漂移热力图"),
        ("threshold_curve.png", "F1(w) 随阈值变化"),
        ("base_model_effect.png", "换基模的收益"),
    ]:
        if (FIGURE_DIR / name).exists():
            L.append(f"![{cap}](outputs/figures/{name})\n")

    return "\n".join(L) + "\n"



# ── 实验日志 ─────────────────────────────────────────────────────────────

def build_experiment_log(results, logs, runs):
    L = ["# 实验日志（make_report.py 自动生成）\n"]
    any_lg = next(iter(logs.values()), {})
    cfg0 = any_lg.get("config", {})
    L += ["## 环境\n",
          f"- Python 3.12 · PyTorch {cfg0.get('torch', '—')} · Apple M1 Pro / MPS",
          "- 数据：LCQMC 30k 训练 / 8.8k val / 12.5k test；BQ 8.6k、AFQMC 4.3k 只做域外评测",
          "- 统一超参：4 层 BERT、2 epochs、batch 64、lr 3e-5、warmup 10%、seed 42（算力取舍）",
          "- 动态 padding（batch 内最长）+ 一次性 tokenize；MPS 上关闭梯度裁剪（逐参数裁剪极慢，2e-5 也不需要）\n"]

    L += ["## 每个 run 的逐 epoch 指标\n"]
    for r in runs:
        lg = logs.get(r)
        if not lg or not lg.get("epochs"):
            continue
        cfg = lg.get("config", {})
        L.append(f"### {PRETTY.get(r, r)}\n")
        L.append(f"- 基模：{cfg.get('base_model', '—')} · 层数 {cfg.get('layers', '—')} · "
                 f"损失 {cfg.get('loss', '—')} · 参数 {cfg.get('params', 0)/1e6:.1f}M")
        L.append("- | epoch | train_loss | val Acc | val F1(w) | val F1(+) | 阈值 | 耗时 |")
        L.append("  |---:|---:|---:|---:|---:|---:|---:|")
        for e in lg["epochs"]:
            thr_s = "argmax" if r.startswith("cross") else f"{e.get('threshold', 0):.3f}"
            L.append(f"  | {e['epoch']} | {e['train_loss']:.4f} | {e['val_accuracy']:.4f} | "
                     f"{e['val_f1_weighted']:.4f} | {e['val_f1_pos']:.4f} | "
                     f"{thr_s} | {e['epoch_time_s']:.0f}s |")
        sm = lg.get("summary", {})
        L.append(f"\n  总训练 {sm.get('total_train_s', 0)/60:.1f} min；"
                 f"最优 epoch {sm.get('best_epoch', '—')}；"
                 f"最优 {sm.get('best_select_metric', '—')} = {sm.get('best_value', '—')}\n")
    return "\n".join(L) + "\n"


def main():
    setup_font()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results()
    logs = load_logs()
    runs = ordered_runs(results)
    print(f"读到 {len(results)} 份结果：{runs}")

    plot_training_curves(logs)
    plot_in_domain(results, runs)
    plot_scores(results, runs)
    plot_threshold_drift(results, runs)
    plot_threshold_curve(results, runs)
    plot_base_model_effect(results)

    md = build_markdown(results, logs, runs)
    (ROOT / "RESULTS.md").write_text(md, encoding="utf-8")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "EXPERIMENT_LOG.md").write_text(build_experiment_log(results, logs, runs), encoding="utf-8")
    print("→ RESULTS.md")

    # 机器可读汇总
    summary = {}
    for r in runs:
        d = results[r]
        summary[r] = {
            "model_type": d.get("model_type"),
            "base_model": d.get("base_model"),
            "layers": d.get("layers"),
            "ckpt_threshold": d.get("ckpt_threshold"),
            "datasets": {k: {"frozen": {m: v for m, v in d["datasets"][k]["frozen"].items()},
                             "recalibrated": {m: v for m, v in d["datasets"][k]["recalibrated"].items()}}
                         for k in d["datasets"]},
        }
    (ROOT / "outputs" / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ outputs/summary.json")


if __name__ == "__main__":
    main()
