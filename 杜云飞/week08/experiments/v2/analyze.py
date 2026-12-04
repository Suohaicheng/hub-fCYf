#!/usr/bin/env python
"""v2 统计分析：阈值敏感性 / 校准 / 混淆矩阵 / bootstrap CI / 配对显著性 / 阈值迁移。

解决 v1 报告里的三个统计问题
--------------------------
1. **口径混淆**：ARCHITECTURE 4.1 的「F1(正例)」列和「F1(weighted)」列数值完全一样
   （0.6765 / 0.6750），说明那一列其实是 weighted F1 抄了一遍。本文用同一个脚本对每个
   checkpoint 同时算 f1_weighted 与 f1_pos（正类F1），把两个数摆在一张表里。
2. **只报最优点**：v1 只报阈值搜索的 argmax。阈值曲线能看出这个最优是「平台」还是「尖峰」，
   平台宽 = 工程上好部署，尖峰 = 阈值不可移植。
3. **没有不确定性**：0.01 的差值到底是模型差异还是抽样噪声？用 bootstrap 给 CI，
   并对「同一批验证样本」做配对 bootstrap 检验差值（配对能消掉样本难度带来的共同方差）。

输出
----
    models.json        每个模型的指标 + CI + 阈值曲线 + 校准分箱 + 混淆矩阵
    pairs.json         指定模型对的配对 bootstrap 差值检验
    scores/*.npz       每个模型的逐条分数（供复算，不进 git 也能重跑）
    summary.md         人读的汇总表
    figures/v2_*.png   阈值曲线 / 校准曲线 / 混淆矩阵 / CI 森林图 / 差值 CI

用法
----
    python experiments/v2/analyze.py --models experiments/v2/analysis_models.json \
        --outdir experiments/v2/runs/analysis --split validation
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
import time
from pathlib import Path

# Windows 控制台默认 GBK，输出 Δ/≤/− 这类字符会直接抛 UnicodeEncodeError 并让整步 exit=1。
# 这里把 stdout 强制成 utf-8，保证「跑完 32 个模型后死在最后一行 print」这种坑不再发生。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 中文字体：Windows 自带雅黑；没有就退黑体，避免图上全是方块
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from transformers import BertTokenizer

HERE = Path(__file__).resolve().parent            # experiments/v2
ROOT = HERE.parent.parent                          # 项目根
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from dataset import CrossEncoderDataset, PairDataset      # noqa: E402
from model import build_biencoder, build_crossencoder     # noqa: E402
from train_v2 import BiEncoderV2                          # noqa: E402  A2 的投影头结构

BINS = 10
N_BOOT = 1000
RNG = np.random.default_rng(20261128)


# ---------------------------------------------------------------- 打分
@torch.no_grad()
def score_biencoder(model, rows, tokenizer, device, max_length=64, batch_size=64):
    sims = []
    for i in range(0, len(rows), batch_size):
        block = rows[i:i + batch_size]
        enc_a = tokenizer([r["sentence1"] for r in block], padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt")
        enc_b = tokenizer([r["sentence2"] for r in block], padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt")
        ea = model.encode(enc_a["input_ids"].to(device), enc_a["attention_mask"].to(device),
                          enc_a["token_type_ids"].to(device))
        eb = model.encode(enc_b["input_ids"].to(device), enc_b["attention_mask"].to(device),
                          enc_b["token_type_ids"].to(device))
        sims.extend(F.cosine_similarity(ea, eb).cpu().tolist())
    return np.array(sims, dtype=np.float64)


@torch.no_grad()
def score_crossencoder(model, rows, tokenizer, device, max_length=128, batch_size=64):
    probs = []
    for i in range(0, len(rows), batch_size):
        block = rows[i:i + batch_size]
        enc = tokenizer([r["sentence1"] for r in block], [r["sentence2"] for r in block],
                        padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device),
                       enc["token_type_ids"].to(device))
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return np.array(probs, dtype=np.float64)


def build_model(spec, device):
    ckpt = torch.load(ROOT / spec["ckpt"], map_location="cpu", weights_only=False)
    saved = ckpt.get("args", {}) or {}
    pool = saved.get("pool") or spec.get("pool") or "mean"
    layers = saved.get("num_hidden_layers", spec.get("num_hidden_layers"))
    if spec["kind"] == "crossencoder":
        model = build_crossencoder(bert_path=spec["bert_path"], num_hidden_layers=layers)
        model.load_state_dict(ckpt["state_dict"])
    else:
        base = build_biencoder(bert_path=spec["bert_path"], pool=pool, num_hidden_layers=layers)
        proj = int(saved.get("proj_dim") or spec.get("proj_dim") or 0)
        model = BiEncoderV2(base, proj_dim=proj)
        model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(device).eval(), ckpt, saved


# ---------------------------------------------------------------- 指标
def curve_metrics(labels, scores, grid):
    out = []
    for t in grid:
        pred = (scores >= t).astype(int)
        out.append({
            "t": float(t),
            "acc": float(accuracy_score(labels, pred)),
            "f1_w": float(f1_score(labels, pred, average="weighted", zero_division=0)),
            "f1_pos": float(f1_score(labels, pred, average="binary", zero_division=0)),
            "prec": float(precision_score(labels, pred, zero_division=0)),
            "rec": float(recall_score(labels, pred, zero_division=0)),
        })
    return out


def metrics_at(labels, scores, t):
    pred = (scores >= t).astype(int)
    return {
        "threshold": float(t),
        "acc": float(accuracy_score(labels, pred)),
        "f1_w": float(f1_score(labels, pred, average="weighted", zero_division=0)),
        "f1_pos": float(f1_score(labels, pred, average="binary", zero_division=0)),
        "prec_pos": float(precision_score(labels, pred, zero_division=0)),
        "rec_pos": float(recall_score(labels, pred, zero_division=0)),
        "auc": float(roc_auc_score(labels, scores)),
        "cm": confusion_matrix(labels, pred, labels=[0, 1]).tolist(),
    }


def best_threshold(labels, scores, grid, key="f1_w"):
    """与 v1 evaluate.py 一致：按 weighted F1 取最优（并列取更小的阈值，与 v1 行为一致）。"""
    best_t, best_v = grid[0], -1.0
    for t in grid:
        pred = (scores >= t).astype(int)
        v = f1_score(labels, pred, average="weighted", zero_division=0) if key == "f1_w" \
            else f1_score(labels, pred, average="binary", zero_division=0)
        if v > best_v + 1e-12:
            best_v, best_t = v, t
    return float(best_t), float(best_v)


def bootstrap(labels, scores, t, n_boot=N_BOOT, seed=7):
    """对同一批样本做有放回重采样，固定阈值，给 acc / f1_pos / f1_w / auc 的 95% CI。"""
    rng = np.random.default_rng(seed)
    n = len(labels)
    vals = {"acc": [], "f1_pos": [], "f1_w": [], "auc": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y, s = labels[idx], scores[idx]
        pred = (s >= t).astype(int)
        vals["acc"].append(accuracy_score(y, pred))
        vals["f1_pos"].append(f1_score(y, pred, average="binary", zero_division=0))
        vals["f1_w"].append(f1_score(y, pred, average="weighted", zero_division=0))
        try:
            vals["auc"].append(roc_auc_score(y, s))
        except ValueError:
            vals["auc"].append(float("nan"))
    return {k: {"lo": float(np.nanpercentile(v, 2.5)), "hi": float(np.nanpercentile(v, 97.5)),
                "sd": float(np.nanstd(v))} for k, v in vals.items()}


def calibration(labels, scores, n_bins=BINS):
    """等宽分箱可靠性图：每箱平均预测分 vs 实际正例率；ECE = Σ(n_i/N)|acc_i - conf_i|。"""
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (scores >= lo) & (scores < hi) if i < n_bins - 1 else (scores >= lo) & (scores <= hi)
        n = int(mask.sum())
        if n == 0:
            bins.append({"lo": lo, "hi": hi, "n": 0, "conf": None, "frac_pos": None})
            continue
        conf = float(scores[mask].mean())
        frac = float(labels[mask].mean())
        bins.append({"lo": float(lo), "hi": float(hi), "n": n, "conf": conf, "frac_pos": frac})
        ece += n / len(labels) * abs(frac - conf)
    return {"bins": bins, "ece": float(ece)}


def threshold_transfer(labels, scores, grid):
    """把阈值学到一半样本、在另一半上评估：量化「在同一批 val 上搜阈值再评估」的乐观偏差。"""
    n = len(labels)
    half = n // 2
    out = []
    for a, b in ((slice(0, half), slice(half, n)), (slice(half, n), slice(0, half))):
        t, _ = best_threshold(labels[a], scores[a], grid)
        m = metrics_at(labels[b], scores[b], t)
        m["t_from_half"] = t
        out.append(m)
    return {
        "acc_mean": float(np.mean([m["acc"] for m in out])),
        "f1_pos_mean": float(np.mean([m["f1_pos"] for m in out])),
        "f1_w_mean": float(np.mean([m["f1_w"] for m in out])),
        "folds": out,
    }


# ---------------------------------------------------------------- 绘图
def plot_threshold_curves(results, path):
    sel = [r for r in results if r.get("plot", False)]
    if not sel:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for r in sel:
        ts = [p["t"] for p in r["curve"]]
        axes[0].plot(ts, [p["f1_pos"] for p in r["curve"]], label=r["label"])
        axes[1].plot(ts, [p["acc"] for p in r["curve"]], label=r["label"])
        axes[0].axvline(r["best"]["threshold"], color="gray", ls=":", lw=0.8)
    axes[0].set_title("F1(正例) vs 阈值"); axes[1].set_title("Accuracy vs 阈值")
    for ax in axes:
        ax.set_xlabel("阈值"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_calibration(results, path):
    sel = [r for r in results if r.get("plot", False)]
    if not sel:
        return
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="完美校准")
    for r in sel:
        xs = [b["conf"] for b in r["calib"]["bins"] if b["n"] > 0]
        ys = [b["frac_pos"] for b in r["calib"]["bins"] if b["n"] > 0]
        ax.plot(xs, ys, "o-", ms=3, lw=1, label=f"{r['label']} (ECE={r['calib']['ece']:.3f})")
    ax.set_xlabel("平均预测分（模型置信度）"); ax.set_ylabel("实际正例率")
    ax.set_title("可靠性图（分数越高是否越可信）"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusions(results, path):
    sel = [r for r in results if r.get("plot", False)]
    if not sel:
        return
    n = len(sel)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.0))
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, sel):
        cm = np.array(r["best"]["cm"])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["pred 0", "pred 1"]); ax.set_yticks([0, 1], ["真 0", "真 1"])
        ax.set_title(f"{r['label']}\nacc={r['best']['acc']:.3f} F1pos={r['best']['f1_pos']:.3f}", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_forest(results, path):
    sel = [r for r in results if r.get("plot", False)]
    if not sel:
        return
    fig, ax = plt.subplots(figsize=(7.4, 0.5 * len(sel) + 1.4))
    ys = np.arange(len(sel))
    for i, r in enumerate(sel):
        b = r["boot"]
        ax.errorbar(r["best"]["f1_pos"], i, xerr=[[r["best"]["f1_pos"] - b["f1_pos"]["lo"]],
                                                 [b["f1_pos"]["hi"] - r["best"]["f1_pos"]]],
                    fmt="o", color="#1f77b4", capsize=3)
        ax.errorbar(r["best"]["acc"], i + 0.18, xerr=[[r["best"]["acc"] - b["acc"]["lo"]],
                                                     [b["acc"]["hi"] - r["best"]["acc"]]],
                    fmt="s", color="#ff7f0e", capsize=3, alpha=0.8)
    ax.set_yticks(ys, [r["label"] for r in sel], fontsize=8)
    ax.set_xlabel("指标值（95% bootstrap CI）"); ax.set_title("蓝=F1(正例)  橙=Accuracy")
    ax.grid(alpha=0.3, axis="x"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_pair_diffs(pairs, path):
    if not pairs:
        return
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(pairs) + 1.2))
    for i, p in enumerate(pairs):
        d = p["delta_f1_pos"]
        ax.errorbar(d["mean"], i, xerr=[[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]],
                    fmt="o", capsize=3, color="#2ca02c")
    ax.axvline(0, color="black", lw=1, ls="--")
    ax.set_yticks(range(len(pairs)), [p["label"] for p in pairs], fontsize=8)
    ax.set_xlabel("ΔF1(正例)：B − A（95% 配对 bootstrap CI）")
    ax.set_title("差值是否显著（跨过 0 = 不显著）"); ax.grid(alpha=0.3, axis="x")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- 配对检验
def paired_delta(labels, s_a, s_b, t_a, t_b, n_boot=N_BOOT, seed=11):
    """配对 bootstrap：同一批重采样索引下算两个模型的差值，消掉样本难度的共同方差。"""
    rng = np.random.default_rng(seed)
    n = len(labels)
    d_f1p, d_acc, d_f1w = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y = labels[idx]
        pa = (s_a[idx] >= t_a).astype(int)
        pb = (s_b[idx] >= t_b).astype(int)
        d_f1p.append(f1_score(y, pb, average="binary", zero_division=0)
                     - f1_score(y, pa, average="binary", zero_division=0))
        d_acc.append(accuracy_score(y, pb) - accuracy_score(y, pa))
        d_f1w.append(f1_score(y, pb, average="weighted", zero_division=0)
                     - f1_score(y, pa, average="weighted", zero_division=0))
    def pack(v):
        v = np.array(v)
        return {"mean": float(v.mean()), "lo": float(np.percentile(v, 2.5)),
                "hi": float(np.percentile(v, 97.5)),
                "p_le_0": float((v <= 0).mean()), "p_ge_0": float((v >= 0).mean())}
    return {"delta_f1_pos": pack(d_f1p), "delta_acc": pack(d_acc), "delta_f1_w": pack(d_f1w)}


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="v2 统计分析（阈值/校准/CI/配对检验）")
    ap.add_argument("--models", default=str(HERE / "analysis_models.json"))
    ap.add_argument("--outdir", default=str(HERE / "runs" / "analysis"))
    ap.add_argument("--split", default="validation")
    ap.add_argument("--grid", default=201, type=int)
    ap.add_argument("--n_boot", default=N_BOOT, type=int)
    ap.add_argument("--plots", default=1, type=int)
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    (outdir / "scores").mkdir(parents=True, exist_ok=True)
    figdir = outdir / "fig"
    figdir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(Path(args.models).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid = np.linspace(0.0, 1.0, args.grid)
    results, score_map, label_map = [], {}, {}

    for spec in cfg["models"]:
        if not (ROOT / spec["ckpt"]).exists():
            print(f"[skip] {spec['label']}：ckpt 不存在 {spec['ckpt']}")
            continue
        t0 = time.time()
        data_dir = ROOT / spec.get("data", "data/afqmc")
        rows = [json.loads(l) for l in open(data_dir / f"{args.split}.jsonl", encoding="utf-8") if l.strip()]
        labels = np.array([int(r["label"]) for r in rows])
        bert_path = spec.get("bert_path") or cfg.get("bert_path") or "D:/AI_learn/Model/bert-base-chinese"
        tokenizer = BertTokenizer.from_pretrained(bert_path)
        spec.setdefault("bert_path", bert_path)
        model, ckpt, saved = build_model(spec, device)

        if spec["kind"] == "crossencoder":
            scores = score_crossencoder(model, rows, tokenizer, device)
        else:
            scores = score_biencoder(model, rows, tokenizer, device,
                                     max_length=int(spec.get("max_length", 64)))
            scores = (scores + 1.0) / 2.0      # 余弦 [-1,1] → [0,1]，好和 crossencoder 的概率放同一张图

        best_t, _ = best_threshold(labels, scores, grid, "f1_w")
        best = metrics_at(labels, scores, best_t)
        # 「不调阈值」的默认判据：CrossEncoder 用 argmax(0.5)，BiEncoder 用余弦 0.5
        # （余弦已重标到 [0,1]，raw 0.5 ↔ 0.75）。这一列用来区分「模型不行」和「阈值没调」。
        default_t = 0.5 if spec["kind"] == "crossencoder" else 0.75
        default = metrics_at(labels, scores, default_t)
        if spec["kind"] != "crossencoder":
            best["threshold_raw_cosine"] = 2 * best["threshold"] - 1
            default["threshold_raw_cosine"] = 0.5
        best_pos_t, _ = best_threshold(labels, scores, grid, "f1_pos")
        best_pos = metrics_at(labels, scores, best_pos_t)

        res = {
            "label": spec["label"],
            "kind": spec["kind"],
            "ckpt": spec["ckpt"],
            "data": spec.get("data", "data/afqmc"),
            "n": int(len(labels)),
            "pos_rate": float(labels.mean()),
            "majority_base": float(max(labels.mean(), 1 - labels.mean())),
            "ckpt_epoch": ckpt.get("epoch"),
            "saved_threshold": ckpt.get("threshold"),
            "best": best,
            "default": default,
            "best_by_f1_pos": best_pos,
            "curve": curve_metrics(labels, scores, grid),
            "calib": calibration(labels, scores),
            "boot": bootstrap(labels, scores, best_t, args.n_boot),
            "transfer_threshold": threshold_transfer(labels, scores, grid),
            "plot": bool(spec.get("plot", False)),
            "note": spec.get("note", ""),
            "elapsed_s": round(time.time() - t0, 1),
        }
        results.append(res)
        key = spec["label"]
        score_map[key] = scores
        label_map[key] = labels
        np.savez_compressed(outdir / "scores" / f"{key.replace(' ', '_').replace('/', '_')}.npz",
                            scores=scores, labels=labels)
        print(f"[{len(results)}/{len(cfg['models'])}] {key}: acc={best['acc']:.4f} "
              f"f1_pos={best['f1_pos']:.4f} f1_w={best['f1_w']:.4f} thr={best_t:.2f} "
              f"auc={best['auc']:.4f} ({res['elapsed_s']}s)")

    # 配对检验
    pairs = []
    for pd in cfg.get("pairs", []):
        a, b = pd["a"], pd["b"]
        if a not in score_map or b not in score_map:
            print(f"[skip pair] {a} / {b}")
            continue
        ra = next(r for r in results if r["label"] == a)
        rb = next(r for r in results if r["label"] == b)
        d = paired_delta(label_map[a], score_map[a], score_map[b],
                         ra["best"]["threshold"], rb["best"]["threshold"], args.n_boot)
        pairs.append({"label": pd.get("label", f"{b} − {a}"), "a": a, "b": b,
                      "why": pd.get("why", ""), **d})
        print(f"  ΔF1pos({b} − {a}) = {d['delta_f1_pos']['mean']:+.4f} "
              f"[{d['delta_f1_pos']['lo']:+.4f},{d['delta_f1_pos']['hi']:+.4f}] "
              f"P(Δ≤0)={d['delta_f1_pos']['p_le_0']:.3f}")

    payload = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "split": args.split, "n_boot": args.n_boot, "grid": args.grid,
               "models": results, "pairs": pairs}
    (outdir / "models.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.plots:
        plot_threshold_curves(results, figdir / "v2_threshold_curves.png")
        plot_calibration(results, figdir / "v2_calibration.png")
        plot_confusions(results, figdir / "v2_confusion.png")
        plot_forest(results, figdir / "v2_forest_ci.png")
        plot_pair_diffs(pairs, figdir / "v2_pair_diff_ci.png")

    # 人读汇总表
    lines = ["| 模型 | n | ACC | 95%CI | F1w | F1(正例) | 95%CI | AUC | 阈值 | 默认判据ACC | 默认判据F1w | 阈值迁移ACC | 多数类基线 | ECE |",
             "|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        b, bo, d = r["best"], r["boot"], r["default"]
        lines.append(
            f"| {r['label']} | {r['n']} | {b['acc']:.4f} | "
            f"[{bo['acc']['lo']:.3f},{bo['acc']['hi']:.3f}] | {b['f1_w']:.4f} | "
            f"{b['f1_pos']:.4f} | [{bo['f1_pos']['lo']:.3f},{bo['f1_pos']['hi']:.3f}] | "
            f"{b['auc']:.4f} | {b['threshold']:.2f} | {d['acc']:.4f} | {d['f1_w']:.4f} | "
            f"{r['transfer_threshold']['acc_mean']:.4f} | {r['majority_base']:.4f} | {r['calib']['ece']:.3f} |")
    (outdir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n→ {outdir}")


if __name__ == "__main__":
    main()
