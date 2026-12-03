#region 0. 模块文档与导入
"""
跨数据集对照实验：三个数据集统一口径重新评估

为什么需要这个脚本：
  1. 三个验证集的类别分布不同 —— AFQMC 是 31:69，LCQMC / BQ 是 50:50。
     直接横向比 accuracy 会被「多数类基线」污染：AFQMC 上 ACC=66.45% 其实
     低于「全判不相似」的 69.00%，而 BQ 上 80.67% 是实打实的高于 50.22%。
  2. 训练日志（biencoder_*_log.json）只存了 weighted-F1，没有 F1(正例)、
     balanced accuracy、AUC。这里统一从 checkpoint 重新评估，指标口径对齐。
  3. 顺带做一次「域外迁移」：AFQMC 训好的模型直接拿去评 LCQMC 验证集，
     回答 ARCHITECTURE.md 6.1 里「跨数据集预热」到底有没有空间。

产物：
  experiments/v1/dataset_compare.json          全部指标（机器可读）
  outputs/figures/dataset_comparison_bar.png   两栏对比图（人可读）
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from transformers import BertTokenizer
#endregion


#region 1. 路径与实验清单
HERE       = Path(__file__).resolve().parent                   # experiments/v1
ROOT       = HERE.parent.parent                                # 项目根目录
SRC        = ROOT / "src"                                      # 复用 src/ 的模型与评估函数
RUNS_DIR   = HERE / "runs"                                     # 各 run 的产物目录
FIG_DIR    = ROOT / "outputs" / "figures"                      # 图表输出目录

# 预训练 BERT 的实际位置随目录搬家变过几次，这里按候选列表探测，避免硬编码失效
_BERT_CANDIDATES = [
    ROOT.parent.parent / "Model" / "bert-base-chinese",                        # 当前实际位置
    ROOT.parent.parent / "pretrain_models" / "bert-base-chinese",              # 旧位置 1
    ROOT.parent.parent / "course-related" / "pretrain_models" / "bert-base-chinese",  # 旧位置 2
]
BERT_PATH = next((p for p in _BERT_CANDIDATES if p.exists()), _BERT_CANDIDATES[0])

sys.path.insert(0, str(SRC))                                   # 让 src/ 下的模块可导入
from model import build_biencoder                              # noqa: E402
from dataset import PairDataset                                # noqa: E402
from evaluate import eval_biencoder                            # noqa: E402

# 要重评的 run：label 是图例名，run 是 experiments/v1/runs 下的目录名，
# data 是评估用的数据集目录（hardneg 的验证集与 afqmc 完全相同，统一评在 afqmc 上）
SPECS = [
    {"label": "AFQMC 1ep cosine",           "run": "baseline-e1",            "data": "afqmc",     "family": "afqmc"},
    {"label": "AFQMC 1ep triplet",          "run": "ablation-loss-triplet",  "data": "afqmc",     "family": "afqmc_tri"},
    {"label": "AFQMC 3ep cosine",           "run": "ablation-epochs-3",      "data": "afqmc",     "family": "afqmc"},
    {"label": "AFQMC 1ep cosine + hardneg", "run": "ablation-neg-hard",      "data": "afqmc",     "family": "afqmc_hn"},
    {"label": "LCQMC 1ep cosine",           "run": "data-lcqmc-e1",          "data": "lcqmc",     "family": "lcqmc"},
    {"label": "LCQMC 1ep triplet",          "run": "data-lcqmc-triplet-e1",  "data": "lcqmc",     "family": "lcqmc_tri"},
    {"label": "BQ 1ep cosine",              "run": "data-bq-e1",             "data": "bq_corpus", "family": "bq"},
]

# 配色沿用 compare_methods.py 的色板，按数据集分组，triplet 用深色区分
COLORS = {
    "afqmc":     "#2196F3",
    "afqmc_tri": "#0D47A1",
    "afqmc_hn":  "#90CAF9",
    "lcqmc":     "#4CAF50",
    "lcqmc_tri": "#1B5E20",
    "bq":        "#FF9800",
}
#endregion


#region 2. 指标计算
def labels_of(data_name):
    """读验证集标签，用于算样本量与多数类基线。"""
    path = ROOT / "data" / data_name / "validation.jsonl"
    labels = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                labels.append(int(json.loads(line)["label"]))
    return np.array(labels)


def full_metrics(sims, labels, threshold):
    """用固定阈值算全套指标：ACC / weighted-F1 / F1(正例) / balanced-ACC / AUC。"""
    sims   = np.asarray(sims)
    labels = np.asarray(labels)
    preds  = (sims >= threshold).astype(int)

    majority = max(labels.mean(), 1 - labels.mean())            # 多数类基线（全判同一类）

    try:
        auc = float(roc_auc_score(labels, sims))                # 阈值无关，衡量排序能力
    except ValueError:
        auc = float("nan")

    return {
        "n":              int(len(labels)),
        "pos_rate":       float(labels.mean()),                 # 正例占比
        "majority_base":  float(majority),                      # 多数类基线
        "threshold":      float(threshold),
        "accuracy":       float(accuracy_score(labels, preds)),
        "f1_weighted":    float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "f1_pos":         float(f1_score(labels, preds, pos_label=1, zero_division=0)),
        "balanced_acc":   float(balanced_accuracy_score(labels, preds)),
        "auc":            auc,
        "acc_minus_majority": float(accuracy_score(labels, preds) - majority),  # 相对基线的净增益
    }


def load_model(ckpt_path, device):
    """按 checkpoint 里记录的 pool / 层数重建模型，避免各 run 配置串味。"""
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    model = build_biencoder(
        bert_path=str(BERT_PATH),
        pool=saved.get("pool", "mean"),
        num_hidden_layers=saved.get("num_hidden_layers"),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def ckpt_of(run_dir):
    """一个 run 目录下只会有 cosine 或 triplet 一个 ckpt，取到即可。"""
    files = sorted((run_dir / "ckpt").glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"{run_dir} 下没有 checkpoint")
    return files[0]
#endregion


#region 3. 主流程：逐 run 重评
def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    tokenizer = BertTokenizer.from_pretrained(str(BERT_PATH))
    label_cache = {}                                            # 同一数据集的标签只读一次
    rows = []

    for spec in SPECS:
        t0 = time.time()
        run_dir = RUNS_DIR / spec["run"]
        ckpt_path = ckpt_of(run_dir)
        model, ckpt = load_model(ckpt_path, device)

        data_name = spec["data"]
        if data_name not in label_cache:
            label_cache[data_name] = labels_of(data_name)

        ds = PairDataset(ROOT / "data" / data_name / "validation.jsonl", tokenizer, max_length=64)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

        # eval_biencoder 会在验证集上重搜阈值，与训练时的口径一致（weighted-F1 最优）
        res = eval_biencoder(model, loader, device, find_threshold=True)
        m = full_metrics(res["similarities"], res["labels"], res["threshold"])
        m.update({
            "label": spec["label"],
            "run": spec["run"],
            "data": data_name,
            "family": spec["family"],
            "ckpt": ckpt_path.relative_to(ROOT).as_posix(),
            "eval_s": round(time.time() - t0, 1),
        })
        rows.append(m)
        print(f"{spec['label']:30s} acc={m['accuracy']:.4f} (基线 {m['majority_base']:.4f}) "
              f"F1(pos)={m['f1_pos']:.4f} bal={m['balanced_acc']:.4f} auc={m['auc']:.4f} "
              f"{m['eval_s']:.0f}s")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    #endregion

    #region 3.5 附加：域外迁移（AFQMC 训练 → LCQMC 验证，阈值沿用 AFQMC 的）
    print("\n[附加] 域外迁移：AFQMC 1ep cosine → LCQMC validation（阈值不重搜）")
    model, ckpt = load_model(ckpt_of(RUNS_DIR / "baseline-e1"), device)
    ds = PairDataset(ROOT / "data" / "lcqmc" / "validation.jsonl", tokenizer, max_length=64)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    fixed_thr = float(ckpt["threshold"])                        # 直接沿用源域阈值，模拟真实迁移
    res = eval_biencoder(model, loader, device, find_threshold=False, threshold=fixed_thr)
    transfer = full_metrics(res["similarities"], res["labels"], fixed_thr)
    transfer.update({
        "label": "AFQMC→LCQMC zero-shot transfer",
        "run": "baseline-e1", "data": "lcqmc", "family": "transfer",
        "ckpt": "experiments/v1/runs/baseline-e1/ckpt/biencoder_cosine_best.pt",
        "source_threshold": fixed_thr,
        "note": "不做任何重训/重搜阈值，直接拿 AFQMC 模型跑 LCQMC 验证集",
    })
    print(f"  acc={transfer['accuracy']:.4f} F1(pos)={transfer['f1_pos']:.4f} AUC={transfer['auc']:.4f}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    #endregion

    #region 4. 落盘 JSON
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "caliber": {
            "model": "BiEncoder（shared BERT, mean pooling, 4 层）",
            "eval_split": "各数据集自带 validation（AFQMC 4,316 / LCQMC 8,802 / BQ 8,620）",
            "threshold": "在每个验证集上按 weighted-F1 重搜 101 个候选阈值，与训练脚本一致",
            "why_balanced_metrics": "三个验证集正负比不同，accuracy 需对照多数类基线才能横向比",
        },
        "runs": rows,
        "transfer": transfer,
    }
    json_path = HERE / "dataset_compare.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n指标已保存 → {json_path}")
    #endregion

    #region 5. 画图
    draw(rows)
    #endregion


#region 5.1 函数：画两栏对比图
def draw(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Windows 自带中文字体；缺失时退回默认字体（图例仍可读，只是中文会变方块）
    for font in ("Microsoft YaHei", "SimHei"):
        if any(font.lower() in f.name.lower() for f in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False                  # 负号正常显示

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    labels = [r["label"] for r in rows]
    ys     = np.arange(len(rows))[::-1]                         # 自上而下按清单顺序排
    colors = [COLORS[r["family"]] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # ── 左图：Accuracy 对照多数类基线 ─────────────────────────────────
    ax = axes[0]
    accs = [r["accuracy"] for r in rows]
    ax.barh(ys, accs, color=colors, alpha=0.85, height=0.6)
    for y, r in zip(ys, rows):                                  # 基线画成黑色竖线标记
        ax.plot([r["majority_base"]] * 2, [y - 0.34, y + 0.34],
                color="black", lw=2, ls=(0, (2, 2)))
        delta_pt = r["acc_minus_majority"] * 100                # 换算成百分点再格式化
        # 数值标在「柱子末端」和「基线标记」两者更靠右的一侧，避免被竖线压住
        x_text = max(r["accuracy"], r["majority_base"]) + 0.015
        ax.text(x_text, y, f"{r['accuracy']:.1%}  ({delta_pt:+.1f}pt)",
                va="center", fontsize=8.5,
                color="#C62828" if delta_pt < 0 else "#2E7D32")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Accuracy（黑色虚线 = 多数类基线）", fontsize=9)
    ax.set_title("Accuracy 必须对照多数类基线读", fontsize=10)
    ax.grid(axis="x", alpha=0.25)

    # ── 右图：F1(正例) 与 Balanced Accuracy ──────────────────────────
    ax = axes[1]
    h = 0.36
    f1s  = [r["f1_pos"] for r in rows]
    bals = [r["balanced_acc"] for r in rows]
    ax.barh(ys + h / 2, f1s,  height=h, color=colors, alpha=0.9, label="F1 (正例)")
    ax.barh(ys - h / 2, bals, height=h, color=colors, alpha=0.45, hatch="//",
            edgecolor="white", label="Balanced Accuracy")
    for y, r in zip(ys, rows):
        ax.text(r["f1_pos"] + 0.015, y + h / 2, f"{r['f1_pos']:.3f}", va="center", fontsize=8)
        ax.text(r["balanced_acc"] + 0.015, y - h / 2, f"{r['balanced_acc']:.3f}", va="center", fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels([])                                      # 行名与左图共用，不重复画
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("分数（0~1）", fontsize=9)
    ax.set_title("不平衡数据看 F1(正例) / Balanced ACC", fontsize=10)
    ax.grid(axis="x", alpha=0.25)

    # ── 共享图例放图底部，避免压住条 ─────────────────────────────────
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#90A4AE", alpha=0.9, label="F1 (正例)"),
        plt.Rectangle((0, 0), 1, 1, color="#90A4AE", alpha=0.45, hatch="//",
                      edgecolor="white", label="Balanced Accuracy"),
        plt.Line2D([0], [0], color="black", lw=2, ls=(0, (2, 2)), label="多数类基线"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 0.0))

    fig.suptitle("跨数据集对照：同口径（4 层 / mean / 1 epoch / max_len 64 / seed 42）", fontsize=11)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    save_path = FIG_DIR / "dataset_comparison_bar.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"对比图已保存 → {save_path}")
#endregion


if __name__ == "__main__":
    if "--plot-only" in sys.argv:                               # 只重画图，不重跑评估（改样式时用）
        _rows = json.load(open(HERE / "dataset_compare.json", encoding="utf-8"))["runs"]
        draw(_rows)
    else:
        main()
