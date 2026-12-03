#!/usr/bin/env python
"""分析多轮结果：主表、错误流转、机制指标（M1/M3/M4/M5/M6/M7）、图。

所有输入都来自 runs/*/errors/*.json|npz 与 triplets/*.MINING.json，
不手抄任何数字（上一轮报告吃过手抄串口径的亏）。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_v3 import (BERT, load_biencoder, load_jsonl, score_pairs)   # noqa: E402
from transformers import BertTokenizer                               # noqa: E402

RUNS = HERE / "runs"
FIG = HERE / "figures"

ROUNDS = [
    ("R1", "R1-converge", "R1_val", "R1 训练到收敛（随机负例）"),
    ("R2-err", "R2-errors", "R2-errors_val", "R2 100% 错例池挖矿（anchor 最近邻）"),
    ("R2-err45", "R2-errors45", "R2-errors45_val", "R2 45% 错例挖矿 + 55% 随机"),
    ("R2-allpool", "R2-allpool", "R2-allpool_val", "R2 100% 全负例池挖矿（上界参考）"),
    ("R2-ctrl", "R2-ctrl-random", "R2-ctrl-random_val", "R2 对照：随机负例续训 2ep"),
    ("R2-m0.1", "R2-m0.1-err", "R2-m0.1-err_val", "R2 错例挖矿 + margin 0.1"),
    ("R2-lrlow", "R2-lrlow-err", "R2-lrlow-err_val", "R2 错例挖矿 + lr/5"),
    ("R3", "R3-errors45", "R3-45_val", "R3 再挖一轮（从 R2-err45 继续 45% 混合）"),
]


def fmt(v, n=4):
    return "—" if v is None else f"{v:.{n}f}"


def load_round(rundir, tag):
    d = RUNS / rundir / "errors"
    m = json.loads((d / f"{tag}_metrics.json").read_text(encoding="utf-8"))
    z = np.load(d / f"{tag}_sims.npz")
    return m, z["sims"], z["labels"]


def transition(sims_a, thr_a, sims_b, thr_b, labels):
    pa = (sims_a >= thr_a).astype(int)
    pb = (sims_b >= thr_b).astype(int)
    ca, cb = pa == labels, pb == labels
    fp_a = (pa == 1) & (labels == 0)
    fn_a = (pa == 0) & (labels == 1)
    res = {
        "n": int(len(labels)),
        "learned_from_fp": int((fp_a & cb).sum()),
        "stuck_fp": int((fp_a & ~cb).sum()),
        "learned_from_fn": int((fn_a & cb).sum()),
        "stuck_fn": int((fn_a & ~cb).sum()),
        "new_fp": int((ca & ~cb & (pb == 1)).sum()),
        "new_fn": int((ca & ~cb & (pb == 0)).sum()),
        "stay_correct": int((ca & cb).sum()),
    }
    old = res["learned_from_fp"] + res["stuck_fp"] + res["learned_from_fn"] + res["stuck_fn"]
    res["old_wrong"] = old
    res["learn_rate"] = (res["learned_from_fp"] + res["learned_from_fn"]) / old if old else None
    res["fp_learn_rate"] = (res["learned_from_fp"] / (res["learned_from_fp"] + res["stuck_fp"])
                            if (res["learned_from_fp"] + res["stuck_fp"]) else None)
    res["fn_learn_rate"] = (res["learned_from_fn"] / (res["learned_from_fn"] + res["stuck_fn"])
                            if (res["learned_from_fn"] + res["stuck_fn"]) else None)
    res["new_err"] = res["new_fp"] + res["new_fn"]
    res["new_err_rate"] = res["new_err"] / int(ca.sum()) if ca.sum() else None
    return res


def score_movement(sims_a, thr_a, sims_b, labels):
    pa = (sims_a >= thr_a).astype(int)
    fp = (pa == 1) & (labels == 0)
    fn = (pa == 0) & (labels == 1)
    d = sims_b - sims_a
    out = {}
    if fp.sum():
        out["fp_delta_median"] = float(np.median(d[fp]))
        out["fp_dir_correct"] = float((d[fp] < 0).mean())
    if fn.sum():
        out["fn_delta_median"] = float(np.median(d[fn]))
        out["fn_dir_correct"] = float((d[fn] > 0).mean())
    return out


def feasibility(triplets_path, ckpt, bert=BERT, margin=0.3, n_sample=3000):
    """M1：三元组在当前模型下有多少不可满足。

    triplet_margin_loss 用欧氏距离：d = sqrt(2-2cos)，约束 d(a,p) - d(a,n) + margin < 0。
    当 margin=0.3 而 cos_an 很高时，d(a,n) - margin 可能小于 d(a,p) 的下限 -> 无解。
    """
    if not Path(triplets_path).exists():
        return None
    rows = load_jsonl(triplets_path)[:n_sample]
    pp = [{"sentence1": r["anchor"], "sentence2": r["positive"], "label": 1} for r in rows]
    pn = [{"sentence1": r["anchor"], "sentence2": r["negative"], "label": 0} for r in rows]
    tok = BertTokenizer.from_pretrained(bert)
    model, dev = load_biencoder(ckpt, bert)
    sp, _ = score_pairs(model, pp, tok, dev)
    sn, _ = score_pairs(model, pn, tok, dev)
    d_ap = np.sqrt(np.maximum(2 - 2 * sp, 0))
    d_an = np.sqrt(np.maximum(2 - 2 * sn, 0))
    gap = d_an - d_ap
    return {
        "n_sampled": len(rows), "margin": margin,
        "cos_ap_median": float(np.median(sp)), "cos_an_median": float(np.median(sn)),
        "gap_median": float(np.median(gap)),
        "frac_satisfied": float((gap > margin).mean()),
        "frac_unsatisfiable": float((gap <= margin).mean()),
        "frac_gap_negative": float((gap <= 0).mean()),
    }


def embedding_drift(ckpt_a, ckpt_b, rows, bert=BERT, n=1000):
    sents = sorted({r["sentence1"] for r in rows})[:n]
    tok = BertTokenizer.from_pretrained(bert)
    embs = []
    for ck in (ckpt_a, ckpt_b):
        model, dev = load_biencoder(ck, bert)
        out = []
        with torch.no_grad():
            for i in range(0, len(sents), 64):
                e = tok(sents[i:i + 64], padding=True, truncation=True, max_length=64,
                        return_tensors="pt").to(dev)
                out.append(model.encode(**e).cpu())
        embs.append(torch.cat(out))
        del model
    cos = F.cosine_similarity(embs[0], embs[1]).numpy()
    return float(cos.mean()), float(np.percentile(cos, 5))


def paired_delta(labels, sims_a, thr_a, sims_b, thr_b, n_boot=1000, seed=7):
    """配对 bootstrap：同一批重采样索引下算两个模型的差值（ACC / F1pos / AUC）。"""
    from sklearn.metrics import accuracy_score as _acc, f1_score as _f1, roc_auc_score as _auc
    rng = np.random.default_rng(seed)
    n = len(labels)
    d = {"acc": [], "f1_pos": [], "auc": []}
    pa = (sims_a >= thr_a).astype(int)
    pb = (sims_b >= thr_b).astype(int)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        y = labels[i]
        d["acc"].append(_acc(y, pb[i]) - _acc(y, pa[i]))
        d["f1_pos"].append(_f1(y, pb[i], average="binary", zero_division=0)
                           - _f1(y, pa[i], average="binary", zero_division=0))
        try:
            d["auc"].append(_auc(y, sims_b[i]) - _auc(y, sims_a[i]))
        except ValueError:
            pass
    out = {}
    for k, v in d.items():
        if not v:
            continue
        v = np.array(v)
        out[k] = {"mean": float(v.mean()), "lo": float(np.percentile(v, 2.5)),
                  "hi": float(np.percentile(v, 97.5)), "p_le_0": float((v <= 0).mean())}
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data, sims = {}, {}
    for name, rundir, tag, _ in ROUNDS:
        m, s, lab = load_round(rundir, tag)
        data[name] = m
        sims[name] = (s, lab, m["threshold"])
    labels = sims["R1"][1]
    val_rows = load_jsonl(HERE.parent.parent / "data" / "afqmc" / "validation.jsonl")

    lines = ["| 轮次 | ACC(重搜阈值) | ACC@R1阈值 | F1w | F1(pos) | AUC | 阈值 | margin | d-prime | 各向异性 | 有效秩 | FP/FN |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name, _, _, _ in ROUNDS:
        m = data[name]
        fixed = m.get("at_fixed_threshold") or {}
        lines.append("| " + " | ".join([
            name, fmt(m["accuracy"]), fmt(fixed.get("accuracy")), fmt(m["f1_weighted"]),
            fmt(m["f1_pos"]), fmt(m["auc"]), f"{m['threshold']:.2f}", f"{m['margin']:.3f}",
            f"{m['dprime']:.2f}", fmt(m.get("aniso_mean_pairwise_cos"), 3),
            fmt(m.get("effective_rank"), 1), f"{m['n_fp']}/{m['n_fn']}",
        ]) + " |")

    # ---------- 配对 bootstrap：相对 R1 的差值是否显著
    pl = ["| 相对 R1 | ΔACC [95%CI] | ΔF1(pos) [95%CI] | ΔAUC [95%CI] | 判定 |",
          "|---|---|---|---|---|"]
    pdelta = {}
    for name in ["R2-err", "R2-err45", "R2-allpool", "R2-ctrl", "R2-m0.1", "R2-lrlow", "R3"]:
        d = paired_delta(labels, sims["R1"][0], sims["R1"][2], sims[name][0], sims[name][2])
        pdelta[name] = d
        ju = ("ACC 显著" if (d["acc"]["lo"] > 0 or d["acc"]["hi"] < 0) else "ACC 不显著")
        pl.append("| " + name + " | " + f"{d['acc']['mean']:+.4f} [{d['acc']['lo']:+.4f},{d['acc']['hi']:+.4f}] | "
                  + f"{d['f1_pos']['mean']:+.4f} [{d['f1_pos']['lo']:+.4f},{d['f1_pos']['hi']:+.4f}] | "
                  + f"{d['auc']['mean']:+.4f} [{d['auc']['lo']:+.4f},{d['auc']['hi']:+.4f}] | {ju} |")

    trans = {}
    for a, b in (("R1", "R2-err"), ("R1", "R2-err45"), ("R1", "R2-allpool"),
                 ("R2-err45", "R3"), ("R1", "R2-ctrl"), ("R1", "R2-m0.1"), ("R1", "R2-lrlow")):
        trans[f"{a}->{b}"] = transition(sims[a][0], sims[a][2], sims[b][0], sims[b][2], labels)

    tl = ["| 流转 | 旧错例数 | 总学会率 | FP 学会率 | FN 学会率 | 新增错误 | 新增错误率 | 净变化 | 分数方向正确率(FP/FN) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for k, v in trans.items():
        a, b = k.split("->")
        mv = score_movement(sims[a][0], sims[a][2], sims[b][0], labels)
        net = (v["learned_from_fp"] + v["learned_from_fn"]) - v["new_err"]
        tl.append("| " + " | ".join([
            k, str(v["old_wrong"]), fmt(v["learn_rate"], 3), fmt(v["fp_learn_rate"], 3),
            fmt(v["fn_learn_rate"], 3), str(v["new_err"]), fmt(v["new_err_rate"], 3),
            f"{net:+d}", f"{mv.get('fp_dir_correct', 0):.2f}/{mv.get('fn_dir_correct', 0):.2f}",
        ]) + " |")

    r1_best = RUNS / "R1-converge" / "ckpt" / "biencoder_triplet_best.pt"
    r2_best = RUNS / "R2-errors" / "ckpt" / "biencoder_triplet_best.pt"
    drift = embedding_drift(r1_best, r2_best, val_rows)
    mining_stat = {}
    for nm in ("R2-errors", "R2-errors45", "R2-allpool", "R3-45"):
        p = HERE / "triplets" / f"{nm}.MINING.json"
        if p.exists():
            mining_stat[nm] = json.loads(p.read_text(encoding="utf-8"))
    mech = {
        "M0_mining_stats": {k: {kk: v[kk] for kk in
                                ("pool", "pool_size", "fp_ratio", "n_hard_neg_used",
                                 "fallback_random", "hard_neg_sim_mean", "hard_neg_sim_p50",
                                 "frac_sim_gt_0.9") if kk in v}
                            for k, v in mining_stat.items()},
        "M1_feasibility": feasibility(HERE / "triplets" / "R2-errors.jsonl", r1_best),
        "M6_embedding_drift": {"mean_cos": drift[0], "p5_cos": drift[1]},
        "M5_frac_unsatisfied_per_epoch": {
            d: [round(e["frac_unsatisfied"], 4) for e in
                json.loads((RUNS / d / "train_log.json").read_text(encoding="utf-8"))]
            for _, d, _, _ in ROUNDS[1:] if (RUNS / d / "train_log.json").exists()},
        "M7_auc_vs_acc": {n: {"auc": data[n]["auc"], "acc": data[n]["accuracy"]} for n in data},
        "M4_train_vs_val": {
            "R1_train_acc": json.loads((RUNS / "R1-converge" / "errors" / "R1_train_metrics.json")
                                       .read_text(encoding="utf-8"))["accuracy"],
            "R1_val_acc": data["R1"]["accuracy"],
        },
    }
    fp_csv = RUNS / "R1-converge" / "errors" / "R1_val_errors.csv"
    m3 = None
    if fp_csv.exists():
        recs = [r for r in csv.DictReader(open(fp_csv, encoding="utf-8-sig")) if r["err"] == "FP"]
        if recs:
            idx = np.array([int(r["idx"]) for r in recs])
            jac = np.array([float(r["jaccard"]) for r in recs])
            dlt = sims["R2-err"][0][idx] - sims["R1"][0][idx]
            hi = jac >= np.median(jac)
            m3 = {"n_fp": len(recs), "jaccard_median": float(np.median(jac)),
                  "delta_median_high_jac": float(np.median(dlt[hi])) if hi.any() else None,
                  "delta_median_low_jac": float(np.median(dlt[~hi])) if (~hi).any() else None}
    mech["M3_jaccard_vs_push"] = m3

    (HERE / "rounds_analysis.json").write_text(json.dumps(
        {"metrics": data, "transitions": trans, "mechanisms": mech, "paired_vs_R1": pdelta},
        ensure_ascii=False, indent=2), encoding="utf-8")

    names = [n for n, _, _, _ in ROUNDS]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].bar(range(len(names)), [data[n]["accuracy"] for n in names], color="#4c72b0")
    axes[0].axhline(data["R1"]["majority_base"], color="black", ls="--", lw=1, label="多数类基线")
    axes[0].set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    axes[0].set_title("ACC（重搜阈值）"); axes[0].legend(fontsize=7)
    axes[1].bar(range(len(names)), [data[n]["auc"] for n in names], color="#55a868")
    axes[1].set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    axes[1].set_title("AUC（与阈值无关）")
    axes[2].bar(range(len(names)), [data[n]["margin"] for n in names], color="#c44e52")
    axes[2].set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    axes[2].set_title("margin = mu_pos - mu_neg")
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(FIG / "rounds_overview.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key in zip(axes, ["R1->R2-err", "R1->R2-err45", "R2-err45->R3"]):
        v = trans[key]
        mat = np.array([[v["learned_from_fp"], v["stuck_fp"]],
                        [v["learned_from_fn"], v["stuck_fn"]]])
        ax.imshow(mat, cmap="Blues")
        for (i, j), x in np.ndenumerate(mat):
            ax.text(j, i, str(x), ha="center", va="center",
                    color="white" if x > mat.max() / 2 else "black")
        ax.set_xticks([0, 1], ["变对（学会）", "仍错"])
        ax.set_yticks([0, 1], ["原 FP", "原 FN"])
        ax.set_title(f"{key}\n新增错误 {v['new_err']}", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "transition_matrix.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4))
    for name, color in (("R1", "#4c72b0"), ("R2-err", "#c44e52"), ("R2-ctrl", "#55a868"), ("R3", "#8172b2")):
        s, lab, _ = sims[name]
        ax.hist(s[lab == 1], bins=60, alpha=0.35, color=color, density=True, label=f"{name} 正例")
        ax.hist(s[lab == 0], bins=60, alpha=0.14, color=color, density=True, linestyle="--")
    ax.set_xlabel("余弦相似度"); ax.set_ylabel("密度")
    ax.set_title("各轮相似度分布（实色=正例，浅色=负例）"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "sim_dist_rounds.png", dpi=150); plt.close(fig)

    if fp_csv.exists() and m3:
        recs = [r for r in csv.DictReader(open(fp_csv, encoding="utf-8-sig")) if r["err"] == "FP"]
        jac = np.array([float(r["jaccard"]) for r in recs])
        idx = np.array([int(r["idx"]) for r in recs])
        dlt = sims["R2-err"][0][idx] - sims["R1"][0][idx]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(jac, dlt, s=6, alpha=0.5)
        ax.axhline(0, color="black", lw=1, ls="--")
        ax.set_xlabel("字符 Jaccard（越高越像同义句）")
        ax.set_ylabel("delta 相似度（R2 - R1，负=被推远）")
        ax.set_title("R1 的 FP：越像同义句，被推远得越多吗？")
        ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(FIG / "jaccard_vs_push.png", dpi=150); plt.close(fig)

    md = ["# v3 迭代难负例：多轮结果", "",
          "> 数据源：runs/*/errors/*_metrics.json、*_sims.npz、triplets/*.MINING.json。由 analyze_rounds.py 生成。", "",
          "## 1. 每轮主表", ""] + lines + ["", "## 1b. 相对 R1 的配对 bootstrap", ""] + pl + ["", "## 2. 错误流转", ""] + tl + [
          "", "## 3. 机制指标（json）", ""] + [
          "    " + l for l in json.dumps(mech, ensure_ascii=False, indent=2).splitlines()]
    (HERE / "ROUNDS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\n".join(pl))
    print("\n".join(tl))
    print(json.dumps(mech, ensure_ascii=False, indent=2)[:2500])


if __name__ == "__main__":
    main()
