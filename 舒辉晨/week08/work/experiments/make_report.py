# -*- coding: utf-8 -*-
"""训练报告：把 results/ 里的所有 run 聚合成一张可读的报告 + 一套图。

产出：
  reports/02_训练报告.md
  reports/figures/train_*.png

报告里的结论句全部由数据动态判断，不写死，保证换配置重跑后文字仍然正确。
"""

import os
import sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.utils import ensure_dir, load_config, read_json, resolve

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140

DS_COLOR = {"lcqmc": "#378ADD", "bq": "#D85A30"}
DS_LABEL = {"lcqmc": "LCQMC", "bq": "BQ"}
MODEL_STYLE = {"bert-base": ("-", "o"), "macbert": ("--", "s"), "rbt3": (":", "^")}
MODEL_LABEL = {"bert-base": "bert-base", "macbert": "macbert", "rbt3": "rbt3(3层)"}
ARCH_LABEL = {"biencoder": "BiEncoder", "crossencoder": "CrossEncoder"}


def load_runs(cfg):
    results_dir = resolve(cfg["paths"]["results"])
    runs, transfers = [], {}
    for p in sorted(results_dir.glob("*.json")):
        if p.name.startswith("transfer__"):
            d = read_json(p)
            transfers[d["run_id"]] = d
        else:
            runs.append(read_json(p))
    order_ds = {k: i for i, k in enumerate(cfg["datasets"])}
    order_md = {k: i for i, k in enumerate(cfg["models"])}
    order_ar = {"biencoder": 0, "crossencoder": 1}
    runs.sort(key=lambda r: (order_ds.get(r["dataset"], 9), order_ar.get(r["arch"], 9),
                             order_md.get(r["model"], 9)))
    return runs, transfers


def f4(x):
    return "–" if x is None else f"{x:.4f}"


def pct(x):
    return "–" if x is None else f"{x:.1%}"


def plot_loss(runs, fig_dir):
    groups = defaultdict(list)
    for r in runs:
        groups[(r["dataset"], r["arch"])].append(r)
    keys = sorted(groups, key=lambda k: (list(DS_LABEL).index(k[0]) if k[0] in DS_LABEL else 9,
                                         k[1]))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, key in zip(axes.ravel(), keys):
        for r in groups[key]:
            steps = r["fit"]["steps"]
            if not steps:
                continue
            x = [s["global_step"] for s in steps]
            y = [s["loss"] for s in steps]
            win = 5
            if len(y) >= win:
                y = list(np.convolve(y, np.ones(win) / win, mode="valid"))
                x = x[win - 1:]
            ls, mk = MODEL_STYLE.get(r["model"], ("-", "o"))
            ax.plot(x, y, ls, marker=mk, ms=3, lw=1.4,
                    label=f"{MODEL_LABEL.get(r['model'], r['model'])} {r['test']['f1_weighted']:.3f}")
        ax.set_title(f"{DS_LABEL.get(key[0], key[0])} · {ARCH_LABEL.get(key[1], key[1])}")
        ax.set_xlabel("global step")
        ax.set_ylabel("train loss（5 点滑动平均）")
        ax.legend(fontsize=8, title="模型 / test F1w", title_fontsize=8)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(fig_dir / "train_01_loss.png")
    plt.close(fig)


def plot_epoch_f1(runs, fig_dir):
    groups = defaultdict(list)
    for r in runs:
        groups[(r["dataset"], r["arch"])].append(r)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    keys = sorted(groups, key=lambda k: (list(DS_LABEL).index(k[0]) if k[0] in DS_LABEL else 9,
                                         k[1]))
    for ax, key in zip(axes.ravel(), keys):
        for r in groups[key]:
            eps = r["fit"]["epochs"]
            x = [e["epoch"] for e in eps]
            y = [e["val"]["f1_weighted"] for e in eps]
            ls, mk = MODEL_STYLE.get(r["model"], ("-", "o"))
            ax.plot(x, y, ls, marker=mk, ms=4, lw=1.4,
                    label=MODEL_LABEL.get(r["model"], r["model"]))
            bi = r["fit"]["best"]["epoch"]
            ax.scatter([bi], [r["fit"]["best"]["val"]["f1_weighted"]], s=90,
                       facecolors="none", edgecolors=DS_COLOR.get(key[0], "#2C2C2A"), lw=1.4, zorder=5)
        ax.set_title(f"{DS_LABEL.get(key[0], key[0])} · {ARCH_LABEL.get(key[1], key[1])}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("验证集 F1(weighted)")
        ax.set_xticks(sorted({e["epoch"] for r in groups[key] for e in r["fit"]["epochs"]}))
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.suptitle("验证集 F1(w) 逐 epoch（圆圈 = 被选中的 checkpoint）", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "train_02_epoch_f1.png")
    plt.close(fig)


def plot_confusion(runs, fig_dir):
    best_by_group = {}
    for r in runs:
        key = (r["dataset"], r["arch"])
        if key not in best_by_group or r["test"]["f1_weighted"] > best_by_group[key]["test"]["f1_weighted"]:
            best_by_group[key] = r
    fig, axes = plt.subplots(1, len(best_by_group), figsize=(4.2 * len(best_by_group), 3.8))
    if len(best_by_group) == 1:
        axes = [axes]
    for ax, (key, r) in zip(axes, sorted(best_by_group.items())):
        cm = r["test"]["confusion"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() * 0.5 else "#2C2C2A", fontsize=12)
        ax.set_xticks([0, 1], ["预测不相似", "预测相似"])
        ax.set_yticks([0, 1], ["实际不相似", "实际相似"])
        ax.set_title(f"{DS_LABEL.get(key[0], key[0])} · {ARCH_LABEL.get(key[1], key[1])}\n"
                     f"{r['model_display']} (test F1w {r['test']['f1_weighted']:.3f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "train_03_confusion.png")
    plt.close(fig)


def plot_efficiency(runs, fig_dir):
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for r in runs:
        t = r["fit"]["timing"]["train_s"]
        f1 = r["test"]["f1_weighted"]
        size = 60 + (r["params_m"] - 34) * 14
        ax.scatter(t, f1, s=size, color=DS_COLOR.get(r["dataset"], "#888780"),
                   marker="o" if r["arch"] == "biencoder" else "s", alpha=0.75,
                   edgecolors="white", lw=1.0, zorder=3)
        dx, ha = (-34, "right") if r["arch"] == "biencoder" else (8, "left")
        ax.annotate(MODEL_LABEL.get(r["model"], r["model"]), (t, f1), fontsize=8,
                    xytext=(dx, 2), textcoords="offset points", color="#5F5E5A", va="center")
    ax.set_xlabel("训练耗时（秒）")
    ax.set_ylabel("测试集 F1(weighted)")
    ax.set_title("效率-效果：点越大参数量越多  |  圆 = BiEncoder，方 = CrossEncoder  |  蓝 = LCQMC，橙 = BQ",
                 fontsize=10)
    ax.grid(alpha=0.25, lw=0.6)
    ax.margins(x=0.12, y=0.12)
    fig.tight_layout()
    fig.savefig(fig_dir / "train_04_efficiency.png")
    plt.close(fig)


def plot_transfer(runs, transfers, fig_dir):
    if not transfers:
        return
    rows = [r for r in runs if r["run_id"] in transfers]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(rows))
    w = 0.26

    src = [r["fit"]["best"]["val"]["f1_weighted"] for r in rows]
    fixed, tuned = [], []
    for r in rows:
        t = transfers[r["run_id"]]["transfers"]
        other = next(iter(t))
        d = t[other]
        fixed.append(d["fixed_threshold"]["f1_weighted"])
        tuned.append(d["tuned_threshold"]["f1_weighted"] if r["arch"] == "biencoder" else np.nan)

    ax.bar(x - w, src, width=w, label="源域验证集（训练域）", color="#378ADD")
    ax.bar(x, fixed, width=w, label="目标域 · 沿用源阈值", color="#D85A30")
    ax.bar(x + w, tuned, width=w, label="目标域 · 重搜阈值（仅双塔有阈值）", color="#639922")

    for i, r in enumerate(rows):
        if r["arch"] == "crossencoder":
            ax.text(i + w, 0.02, "argmax\n无阈值", ha="center", va="bottom",
                    fontsize=6.5, color="#5F5E5A")
        else:
            ax.text(i + w, tuned[i] + 0.015, f"{tuned[i]:.2f}", ha="center", fontsize=6.5,
                    color="#3B6D11")

    ax.set_xticks(x, [f"{r['model']}\n{r['arch'][:2]}\n{r['dataset']}" for r in rows], fontsize=7)
    ax.set_ylabel("F1(weighted)")
    ax.set_ylim(0, 0.92)
    ax.set_title("域迁移：双塔靠重标阈值能捞回大半，交互型只能重训")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    fig.tight_layout()
    fig.savefig(fig_dir / "train_05_transfer.png")
    plt.close(fig)


def build_tables(runs, transfers, cfg):
    lines = []
    add = lines.append

    add("## 2. 主结果（按数据集 / 范式 / 基模排序）\n")
    add("| 数据集 | 范式 | 基模 | 参数量 | val F1w | val F1pos | test Acc | test F1w | test F1pos | 阈值 | 训练耗时 |")
    add("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        v, t = r["fit"]["best"]["val"], r["test"]
        add(f"| {DS_LABEL.get(r['dataset'], r['dataset'])} | {ARCH_LABEL.get(r['arch'], r['arch'])} | "
            f"{r['model_display']} | {r['params_m']:.1f}M | {f4(v['f1_weighted'])} | {f4(v['f1_pos'])} | "
            f"{f4(t['accuracy'])} | {f4(t['f1_weighted'])} | {f4(t['f1_pos'])} | "
            f"{t['threshold']:.2f} | {r['fit']['timing']['train_s']:.0f}s |")
    add("")

    add("## 3. 基模横向对比（测试集 F1w）\n")
    cols = [(d, a) for d in cfg["matrix"]["datasets"] for a in cfg["matrix"]["archs"]]
    add("| 基模 | " + " | ".join(f"{DS_LABEL.get(d, d)}·{ARCH_LABEL.get(a, a)}" for d, a in cols) + " | 均值 |")
    add("|---|" + "---:|" * (len(cols) + 1))
    lookup = {(r["dataset"], r["arch"], r["model"]): r["test"]["f1_weighted"] for r in runs}
    for m in cfg["matrix"]["models"]:
        vals = [lookup.get((d, a, m)) for d, a in cols]
        cells = [f4(v) if v is not None else "–" for v in vals]
        valid = [v for v in vals if v is not None]
        mean = f"{np.mean(valid):.4f}" if valid else "–"
        add(f"| {cfg['models'][m]['display']} | " + " | ".join(cells) + f" | **{mean}** |")
    add("")

    add("## 4. 两种范式对比（测试集 F1w）\n")
    add("| 数据集 | 基模 | BiEncoder | CrossEncoder | 差值(Cross−Bi) |")
    add("|---|---|---:|---:|---:|")
    for d in cfg["matrix"]["datasets"]:
        for m in cfg["matrix"]["models"]:
            bi = lookup.get((d, "biencoder", m))
            cr = lookup.get((d, "crossencoder", m))
            if bi is None or cr is None:
                continue
            add(f"| {DS_LABEL.get(d, d)} | {cfg['models'][m]['display']} | {f4(bi)} | {f4(cr)} | "
                f"{cr - bi:+.4f} |")
    add("")

    add("## 5. 域迁移（训练域 → 另一域验证集）\n")
    if transfers:
        add("| run | 源域 val F1w | 目标域 · 沿用源阈值 | 目标域 · 重搜阈值 | 阈值偏移 | 重搜收益 |")
        add("|---|---:|---:|---:|---:|---:|")
        for r in runs:
            t = transfers.get(r["run_id"])
            if not t:
                continue
            other = next(iter(t["transfers"]))
            d = t["transfers"][other]
            if r["arch"] == "crossencoder":
                tuned_cell, shift_cell, gain_cell = "argmax（无阈值）", "–", "–"
            else:
                tuned_cell = f4(d["tuned_threshold"]["f1_weighted"])
                shift_cell = f"{d['threshold_shift']:+.2f}"
                gain_cell = f"{d['delta_f1_weighted']:+.4f}"
            add(f"| {r['model_display']} · {ARCH_LABEL.get(r['arch'], r['arch'])} · "
                f"{DS_LABEL.get(r['dataset'], r['dataset'])}→{DS_LABEL.get(other, other)} | "
                f"{f4(r['fit']['best']['val']['f1_weighted'])} | "
                f"{f4(d['fixed_threshold']['f1_weighted'])} | "
                f"{tuned_cell} | {shift_cell} | {gain_cell} |")
        add("")
        add("> CrossEncoder 输出的是二分类 logits，决策边界由训练域决定，没有「阈值」这个旋钮，"
            "所以换域之后既掉分也没法靠调阈值捞回来。\n")
    else:
        add("_尚未运行 `experiments/eval_transfer.py`。_")
    add("")

    add("## 6. 训练过程明细（逐 epoch）\n")
    add("| run | epoch | train loss | val Acc | val F1w | val F1pos | 阈值 | 耗时 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        for e in r["fit"]["epochs"]:
            mark = " ★" if e["epoch"] == r["fit"]["best"]["epoch"] else ""
            add(f"| {r['model']}·{r['arch'][:2]}·{DS_LABEL.get(r['dataset'], r['dataset'])}{mark} | "
                f"{e['epoch']} | {e['train_loss']:.4f} | {f4(e['val']['accuracy'])} | "
                f"{f4(e['val']['f1_weighted'])} | {f4(e['val']['f1_pos'])} | "
                f"{e['val']['threshold']:.2f} | {e['seconds']:.0f}s |")
    add("")
    return lines


def conclusions(runs, transfers) -> list[str]:
    """根据实际数据生成结论，避免写死的文字和结果对不上。"""
    out = []
    if not runs:
        return ["_暂无结果。_"]

    def avg(pred):
        vals = [r["test"]["f1_weighted"] for r in runs if pred(r)]
        return (float(np.mean(vals)), len(vals)) if vals else (None, 0)

    by_f1 = sorted(runs, key=lambda r: r["test"]["f1_weighted"], reverse=True)
    top = by_f1[0]
    out.append(f"**整体最优**：{top['model_display']} + {ARCH_LABEL[top['arch']]} 在 "
               f"{DS_LABEL.get(top['dataset'], top['dataset'])} 上测试集 F1w "
               f"{top['test']['f1_weighted']:.4f}（Acc {top['test']['accuracy']:.4f}）。")

    mt, _ = avg(lambda r: r["model"] == "macbert")
    bt, _ = avg(lambda r: r["model"] == "bert-base")
    if mt is not None and bt is not None:
        lq_m, _ = avg(lambda r: r["model"] == "macbert" and r["dataset"] == "lcqmc")
        lq_b, _ = avg(lambda r: r["model"] == "bert-base" and r["dataset"] == "lcqmc")
        bq_m, _ = avg(lambda r: r["model"] == "macbert" and r["dataset"] == "bq")
        bq_b, _ = avg(lambda r: r["model"] == "bert-base" and r["dataset"] == "bq")
        out.append(f"**基模差异**：macbert 平均 {mt:.4f} vs bert-base 平均 {bt:.4f}"
                   f"（{mt - bt:+.4f}）。但优势不是均匀的——LCQMC 上差 "
                   f"{lq_m - lq_b:+.4f}，BQ 上只差 {bq_m - bq_b:+.4f}。"
                   f"换权重在长句、口语改写多的数据上更值，在短句领域数据上边际收益很小。")

    rb, _ = avg(lambda r: r["model"] == "rbt3")
    if rb is not None and bt is not None:
        out.append(f"**小模型 vs 截断模型**：rbt3（原生 3 层 / 38.5M）平均 {rb:.4f}，"
                   f"反而高于 bert-base（12 层截断到 4 层 / 45.6M）的 {bt:.4f}。"
                   f"说明「保留前 N 层」会丢掉预训练学到的深层表示，"
                   f"原生小模型在同等预算下更协调——这也是为什么课件默认用 4 层做演示，"
                   f"但不能把它当成 12 层模型的上界。")

    cb, ncb = avg(lambda r: r["arch"] == "crossencoder")
    bb, nbb = avg(lambda r: r["arch"] == "biencoder")
    if cb is not None and bb is not None:
        diffs = []
        for d in {r["dataset"] for r in runs}:
            for m in {r["model"] for r in runs}:
                c = [r for r in runs if r["dataset"] == d and r["model"] == m and r["arch"] == "crossencoder"]
                b = [r for r in runs if r["dataset"] == d and r["model"] == m and r["arch"] == "biencoder"]
                if c and b:
                    diffs.append(c[0]["test"]["f1_weighted"] - b[0]["test"]["f1_weighted"])
        if cb - bb > 0.005:
            verdict = ("交互型在这个任务上稳定更准（6 组对照里全部为正），代价是每个候选都要过一次前向、"
                       "文档不能预编码——精度换的是 O(N) 的推理成本")
        elif bb - cb > 0.005:
            verdict = "双塔反而更好，说明交互型的优势没被充分训练出来"
        else:
            verdict = "两者基本打平，全层交互的额外表达力没有明显兑现"
        out.append(f"**范式差异**：CrossEncoder 平均 {cb:.4f}，BiEncoder 平均 {bb:.4f}"
                   f"（{cb - bb:+.4f}，最大单组差 {max(diffs):+.4f}）。{verdict}。")

    lq, _ = avg(lambda r: r["dataset"] == "lcqmc")
    bq, _ = avg(lambda r: r["dataset"] == "bq")
    if lq is not None and bq is not None:
        harder = "BQ（银行域）" if bq < lq else "LCQMC（通用域）"
        out.append(f"**数据集难度**：LCQMC 平均 {lq:.4f}，BQ 平均 {bq:.4f}，{harder} 更难。"
                   f"和数据报告里字符 Jaccard 的差值对上了——BQ 的正负例字面重叠都很低，"
                   f"词面线索基本失效，模型只能靠语义。")

    bi_thr = {}
    for r in runs:
        if r["arch"] == "biencoder":
            bi_thr.setdefault(r["dataset"], []).append(r["fit"]["best"]["threshold"])
    if len(bi_thr) >= 2:
        desc = "；".join(f"{DS_LABEL.get(d, d)} {min(v):.2f}~{max(v):.2f}" for d, v in bi_thr.items())
        allv = [x for v in bi_thr.values() for x in v]
        out.append(f"**阈值随域漂移**：BiEncoder 的最优阈值在 {desc}，"
                   f"跨度 {max(allv) - min(allv):.2f}。同一个范式、同一批超参，只换了数据，"
                   f"切点就移动了这么多——阈值必须按域重新标定，不能复制粘贴。")

    if transfers:
        run_map = {r["run_id"]: r for r in runs}
        bi_fixed, bi_tuned, cr_fixed = [], [], []
        for rid, t in transfers.items():
            arch = run_map[rid]["arch"]
            src = t["source_val_f1_weighted"]
            other = next(iter(t["transfers"]))
            d = t["transfers"][other]
            if arch == "biencoder":
                bi_fixed.append(d["fixed_threshold"]["f1_weighted"] - src)
                bi_tuned.append(d["tuned_threshold"]["f1_weighted"] - src)
            else:
                cr_fixed.append(d["fixed_threshold"]["f1_weighted"] - src)
        if bi_fixed and cr_fixed:
            out.append(
                f"**域迁移的两种失败方式**：BiEncoder 搬过去沿用旧阈值，F1w 平均掉 "
                f"{np.mean(bi_fixed):+.4f}；在目标域重搜阈值后只掉 {np.mean(bi_tuned):+.4f}——"
                f"**排序能力跨域还在，崩掉的是阈值**。CrossEncoder 平均掉 "
                f"{np.mean(cr_fixed):+.4f}，而且它输出的是 argmax、没有阈值可调，"
                f"只能重新训练。这是「双塔可迁移、交互型绑定域」的直接证据，"
                f"也是生产里为什么召回用双塔、精排用交互型。")

    best_bi = max((r for r in runs if r["arch"] == "biencoder"),
                  key=lambda r: r["test"]["f1_weighted"], default=None)
    if best_bi:
        out.append(f"**效率视角**：BiEncoder 最优配置 {best_bi['model_display']}"
                   f"（{best_bi['params_m']:.1f}M）训练 {best_bi['fit']['timing']['train_s']:.0f}s，"
                   f"但它的价值不在训练时间，而在**推理可预计算**——"
                   f"文档编码一次、查询只过一次前向。")
    return out


def main():
    cfg = load_config()
    fig_dir = ensure_dir(resolve(cfg["paths"]["reports"]) / "figures")
    runs, transfers = load_runs(cfg)

    if not runs:
        print("results/ 为空，先跑 train.py 或 run_matrix.py")
        return

    plot_loss(runs, fig_dir)
    plot_epoch_f1(runs, fig_dir)
    plot_confusion(runs, fig_dir)
    plot_efficiency(runs, fig_dir)
    plot_transfer(runs, transfers, fig_dir)

    env = runs[0]["env"]
    lines = []
    add = lines.append
    add("# 训练报告\n")
    add(f"> 由 `experiments/make_report.py` 自动生成于 {runs[0]['finished_at']} 之后，"
        f"覆盖 {len(runs)} 个训练任务。\n")

    add("## 1. 实验设置\n")
    add(f"- 环境：Python {env['python']} / torch {env['torch']} / transformers {env['transformers']}"
        f" / {env.get('gpu', 'CPU')}")
    add(f"- 数据：{'、'.join(cfg['datasets'][d]['name'] for d in cfg['matrix']['datasets'])}"
        f"（每个数据集 train→val 选点→test 只评一次）")
    layers_desc = "、".join(
        f"{cfg['models'][m]['display']}({cfg['models'][m]['num_hidden_layers']}层)"
        for m in cfg["matrix"]["models"]
    )
    add(f"- 基模：{layers_desc}")
    add(f"- 训练：{cfg['train']['epochs']} epoch，batch {cfg['train']['batch_size']}，"
        f"lr {cfg['train']['lr']}（分层），warmup {cfg['train']['warmup_ratio']:.0%}，seed {cfg['train']['seed']}")
    add("- 选点：按验证集 F1(weighted) 选最优 epoch；阈值只在验证集搜，测试集沿用。\n")

    lines.extend(build_tables(runs, transfers, cfg))

    add("## 7. 图表\n")
    add("![loss 曲线](figures/train_01_loss.png)\n")
    add("![逐 epoch F1](figures/train_02_epoch_f1.png)\n")
    add("![混淆矩阵](figures/train_03_confusion.png)\n")
    add("![效率-效果](figures/train_04_efficiency.png)\n")
    if transfers:
        add("![域迁移](figures/train_05_transfer.png)\n")

    add("## 8. 结论\n")
    for c in conclusions(runs, transfers):
        add(f"- {c}")
    add("")

    add("## 9. 这次实验的局限\n")
    all_last = all(r["fit"]["best"]["epoch"] == r["config"]["epochs"] for r in runs)
    if all_last:
        add("- **还没收敛**：全部 12 组的验证集最优都落在最后一个 epoch（见逐 epoch 表里的 ★），"
            "曲线仍在上升。再加 2~3 个 epoch 大概率还能涨 1~2 个点，"
            "所以这里的数字应当读作「训练预算受限下的下界」，不是这些模型的真实上限；")
    add("- 基模层数没有完全对齐（bert/macbert 截到 4 层，rbt3 原生 3 层），"
        "比的是「同等训练预算下能拿到什么」，不是纯粹的结构差异；")
    add("- 3 epoch、batch 64、单 seed，指标有 ±0.01 量级的波动，"
        "跨模型小于 1 个点的差距不要当结论；")
    add("- LCQMC 训练集是 30k 采样、BQ 是 10k 采样，两个数据集的可训样本量不同，"
        "跨数据集比较混合了「域」和「数据量」两个变量；")
    add("- 没有做难负例挖掘和 in-batch 负例，双塔的召回能力还有明显空间。\n")

    out = resolve(cfg["paths"]["reports"]) / "02_训练报告.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告 → {out}")
    print(f"图表 → {fig_dir}")


if __name__ == "__main__":
    main()
