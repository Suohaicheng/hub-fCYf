#region 0. 模块文档与导入
"""
多方法效果对比脚本

对比三种文本匹配方式在 AFQMC validation 集上的效果：
  1. BiEncoder + CosineEmbeddingLoss
  2. BiEncoder + TripletLoss
  3. CrossEncoder + CrossEntropyLoss

教学重点：
  1. 三种方式都用 4 层 BERT，1 epoch 训练，控制变量对比 Loss 函数差异
  2. BiEncoder 需阈值搜索，CrossEncoder 直接 argmax——评估方式本身就是知识点
  3. 速度/精度权衡：CrossEncoder 精度最高但推理慢，BiEncoder 可向量化
  4. 输出对比图：正负样本相似度分布（BiEncoder × 2）+ 混淆矩阵（CrossEncoder）

使用方式：
  python compare_methods.py
  python compare_methods.py --split validation --batch_size 64

依赖：
  pip install torch transformers scikit-learn matplotlib
"""

#region 0.1 环境变量与第三方库导入
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from transformers import BertTokenizer

from dataset import PairDataset, CrossEncoderDataset
from evaluate import eval_biencoder, eval_crossencoder, plot_similarity_distribution
from model import build_biencoder, build_crossencoder
#endregion
#endregion

#region 1. 默认路径与全局配置
# ── 默认路径 ──────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent                       # 项目根目录（src 的上一级）
DATA_DIR   = ROOT / "data" / "afqmc"                            # AFQMC 数据目录
BERT_PATH  = ROOT.parent.parent / "pretrain_models" / "bert-base-chinese"  # 预训练 BERT 路径
CKPT_DIR   = ROOT / "outputs" / "checkpoints"                   # 模型 checkpoint 目录
FIG_DIR    = ROOT / "outputs" / "figures"                       # 图表输出目录
LOG_DIR    = ROOT / "outputs" / "logs"                          # 日志输出目录
#endregion

#region 2. 方法配置 【集合:METHODS】
METHODS = [
    {
        "key":       "biencoder_cosine",                       # 方法唯一标识
        "label":     "BiEncoder\n(CosineEmbeddingLoss)",       # 图表显示名称
        "ckpt":      "biencoder_cosine_best.pt",               # 对应 checkpoint 文件名
        "type":      "biencoder",                              # 模型类型：双塔
        "color":     "#2196F3",                                # 图表主色
    },
    {
        "key":       "biencoder_triplet",                      # 方法唯一标识
        "label":     "BiEncoder\n(TripletLoss)",               # 图表显示名称
        "ckpt":      "biencoder_triplet_best.pt",              # 对应 checkpoint 文件名
        "type":      "biencoder",                              # 模型类型：双塔
        "color":     "#4CAF50",                                # 图表主色
    },
    {
        "key":       "crossencoder",                           # 方法唯一标识
        "label":     "CrossEncoder\n(CrossEntropyLoss)",       # 图表显示名称
        "ckpt":      "crossencoder_best.pt",                   # 对应 checkpoint 文件名
        "type":      "crossencoder",                           # 模型类型：交叉编码
        "color":     "#FF9800",                                # 图表主色
    },
]
#endregion

#region 3. 加载并评估单个方法
# ── 加载并评估单个方法 ─────────────────────────────────────────────────────

#region 3.1 函数：加载 checkpoint 并评估单个方法   【函数:load_and_eval(method,tokenizer,device,split,batch_size),return metrics 或 None】
def load_and_eval(method, tokenizer, device, split, batch_size):
    """加载指定方法的 checkpoint，在指定 split 上评估并返回指标字典；checkpoint 不存在时返回 None。"""
    ckpt_path = CKPT_DIR / method["ckpt"]                                  # 拼接 checkpoint 完整路径
    if not ckpt_path.exists():                                             # checkpoint 不存在则跳过
        print(f"  [SKIP] checkpoint 不存在: {ckpt_path}")                  # 打印跳过原因
        return None                                                        # 返回 None 表示无结果

    ckpt      = torch.load(ckpt_path, map_location=device, weights_only=False)  # 加载 checkpoint 到当前设备
    saved     = ckpt.get("args", {})                                       # 取出训练时保存的参数，缺省为空字典

    if method["type"] == "biencoder":                                      # 分支：双塔 BiEncoder
        model = build_biencoder(                                           # 按保存参数构建 BiEncoder
            bert_path=str(BERT_PATH),                                      # 预训练 BERT 路径
            pool=saved.get("pool", "mean"),                                # 池化方式，默认 mean
            num_hidden_layers=saved.get("num_hidden_layers"),              # BERT 层数
        ).to(device)                                                       # 模型移动到 device
        model.load_state_dict(ckpt["state_dict"])                          # 加载模型权重
        model.eval()                                                       # 切换评估模式

        data_path = DATA_DIR / f"{split}.jsonl"                            # 当前 split 的数据文件
        ds     = PairDataset(data_path, tokenizer, max_length=saved.get("max_length", 64))  # 双塔 Pair 数据集
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)        # 评估 DataLoader，不打乱
        metrics = eval_biencoder(model, loader, device)                    # 调用双塔评估，含阈值搜索

    else:  # crossencoder                                               # 分支：交叉编码 CrossEncoder
        model = build_crossencoder(                                        # 构建 CrossEncoder
            bert_path=str(BERT_PATH),                                      # 预训练 BERT 路径
            num_hidden_layers=saved.get("num_hidden_layers"),              # BERT 层数
        ).to(device)                                                       # 模型移动到 device
        model.load_state_dict(ckpt["state_dict"])                          # 加载模型权重
        model.eval()                                                       # 切换评估模式

        data_path = DATA_DIR / f"{split}.jsonl"                            # 当前 split 的数据文件
        ds     = CrossEncoderDataset(data_path, tokenizer, max_length=128) # 交叉编码数据集，最大长度 128
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)  # 评估 DataLoader，不打乱
        metrics = eval_crossencoder(model, loader, device)                 # 调用交叉编码评估，直接 argmax

    metrics["model"] = model                                               # 把模型对象挂到结果中，供后续混淆矩阵使用
    metrics["ckpt"]  = ckpt                                                # 把 checkpoint 挂到结果中
    return metrics                                                         # 返回评估指标字典
#endregion
#endregion

#region 4. 对比可视化
# ── 对比可视化 ────────────────────────────────────────────────────────────

#region 4.1 函数：绘制准确率 / F1 对比柱状图   【函数:plot_comparison_bar(results,save_path),return None】
def plot_comparison_bar(results, save_path):
    """准确率 / F1 对比柱状图"""
    names    = [m["label"]    for m in results]                            # 方法显示名列表
    accs     = [m["accuracy"] for m in results]                            # 各方法 Accuracy 列表
    f1s      = [m["f1"]       for m in results]                            # 各方法 F1 列表
    colors   = [m["color"]    for m in results]                            # 各方法颜色列表

    x = np.arange(len(names))                                              # 柱状图 x 轴位置
    w = 0.35                                                               # 单个柱子的宽度

    fig, ax = plt.subplots(figsize=(9, 5))                                 # 创建 9x5 画布
    bars1 = ax.bar(x - w/2, accs, w, label="Accuracy", color=colors, alpha=0.85)  # 左侧柱子：Accuracy
    bars2 = ax.bar(x + w/2, f1s,  w, label="F1 (weighted)", color=colors, alpha=0.5,  # 右侧柱子：F1
                   hatch="//", edgecolor="white")                          # 斜线填充并加白色边框

    for bar in bars1:                                                      # 给 Accuracy 柱子标注数值
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, # 文本位置：柱中心上方
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)  # 保留 3 位小数
    for bar in bars2:                                                      # 给 F1 柱子标注数值
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, # 文本位置：柱中心上方
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)  # 保留 3 位小数

    ax.set_xticks(x)                                                       # 设置 x 轴刻度位置
    ax.set_xticklabels(names, fontsize=9)                                  # 设置 x 轴方法名
    ax.set_ylim(0, 1.0)                                                    # y 轴范围 0~1
    ax.set_ylabel("Score")                                                 # y 轴标签
    ax.set_title("Method Comparison on AFQMC Validation (4-layer BERT, 1 epoch)")  # 图表标题
    ax.legend()                                                            # 显示图例
    ax.grid(axis="y", alpha=0.3)                                           # 仅 y 方向网格，透明度 0.3
    fig.tight_layout()                                                     # 自动调整布局

    save_path = Path(save_path)                                            # 转成 Path 对象
    save_path.parent.mkdir(parents=True, exist_ok=True)                    # 确保输出目录存在
    fig.savefig(save_path, dpi=150)                                        # 保存图片，dpi=150
    plt.close(fig)                                                         # 关闭画布释放内存
    print(f"  图表已保存 → {save_path}")                                   # 打印保存路径
#endregion

#region 4.2 函数：绘制 BiEncoder 相似度分布对比图   【函数:plot_sim_distributions(biencoder_results,save_path),return None】
def plot_sim_distributions(biencoder_results, save_path):
    """所有 BiEncoder 方法的相似度分布叠放对比"""
    n = len(biencoder_results)                                             # BiEncoder 方法数量
    if n == 0:                                                             # 没有结果直接返回
        return
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), sharey=False)       # 横向排列 n 个子图
    if n == 1:                                                             # 只有一个子图时
        axes = [axes]                                                      # 包成列表方便统一遍历

    for ax, m in zip(axes, biencoder_results):                             # 逐个方法画相似度分布
        sims   = np.array(m["similarities"])                               # 相似度数组
        labels = np.array(m["labels"])                                     # 真实标签数组，1 正 0 负
        ax.hist(sims[labels==1], bins=40, alpha=0.6, label="positive", color="#2196F3", density=True)  # 正样本相似度直方图
        ax.hist(sims[labels==0], bins=40, alpha=0.6, label="negative", color="#F44336", density=True)  # 负样本相似度直方图
        ax.axvline(m["threshold"], color="black", linestyle="--",          # 画阈值竖线
                   label=f"threshold={m['threshold']:.2f}")                # 图例显示阈值
        ax.set_title(m["label"].replace("\n", " "))                        # 子图标题，换行替换成空格
        ax.set_xlabel("Cosine Similarity")                                 # x 轴标签
        ax.legend(fontsize=8)                                              # 显示图例，字号 8

    fig.suptitle("BiEncoder Similarity Distribution (positive vs negative)", y=1.01)  # 总标题
    fig.tight_layout()                                                     # 自动调整布局
    fig.savefig(save_path, dpi=150, bbox_inches="tight")                   # 保存图片，裁剪空白
    plt.close(fig)                                                         # 关闭画布
    print(f"  图表已保存 → {save_path}")                                   # 打印保存路径
#endregion
#endregion

#region 5. 主流程
# ── 主流程 ────────────────────────────────────────────────────────────────

#region 5.1 函数：解析命令行参数   【函数:parse_args(),return argparse.Namespace】
def parse_args():
    parser = argparse.ArgumentParser(description="三种文本匹配方法效果对比")  # 创建参数解析器
    parser.add_argument("--split",      default="validation", choices=["validation", "test"])  # 评估集，默认 validation
    parser.add_argument("--batch_size", default=64, type=int)              # 评估 batch 大小，默认 64
    parser.add_argument("--ckpt_dir",   default=str(CKPT_DIR), type=str,
                        help="checkpoint 目录（默认 outputs/checkpoints）；批量实验时指向汇总目录")
    parser.add_argument("--outdir",     default="", type=str,
                        help="产物根目录（默认项目 outputs/）；传了就只写该目录，不碰 outputs/")
    return parser.parse_args()                                             # 解析并返回参数
#endregion

#region 5.2 函数：主流程   【函数:main(),return None】
def main():
    args   = parse_args()                                                  # 解析命令行参数

    # 产物与输入隔离：--ckpt_dir 指到本轮实验的汇总目录，--outdir 让图和 json 不进 outputs/
    global CKPT_DIR, FIG_DIR, LOG_DIR
    CKPT_DIR = Path(args.ckpt_dir).resolve()
    if args.outdir:
        base = Path(args.outdir).resolve()
        FIG_DIR = base / "fig"
        LOG_DIR = base

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 优先使用 GPU，否则 CPU
    print(f"设备: {device}  评估集: {args.split}")                         # 打印设备与评估集

    tokenizer = BertTokenizer.from_pretrained(str(BERT_PATH))              # 加载 BERT 分词器
    FIG_DIR.mkdir(parents=True, exist_ok=True)                             # 确保图表目录存在

    #region 5.2.1 逐方法评估
    # ── 逐方法评估 ────────────────────────────────────────────────────────
    all_results = []                                                       # 存放所有方法的评估结果
    for m in METHODS:                                                      # 遍历三种方法配置
        print(f"\n{'='*55}")                                               # 打印分隔线
        print(f"加载 {m['key']} ...")                                      # 打印当前加载的方法
        metrics = load_and_eval(m, tokenizer, device, args.split, args.batch_size)  # 加载并评估
        if metrics is None:                                                # checkpoint 不存在则跳过
            continue
        metrics.update({"label": m["label"], "color": m["color"], "key": m["key"],  # 补充显示信息
                        "type": m["type"]})                                # 补充模型类型
        all_results.append(metrics)                                        # 收集结果

    if not all_results:                                                    # 没有任何可用结果
        print("没有可用的 checkpoint，请先运行训练脚本。")                 # 提示先训练
        return
    #endregion

    #region 5.2.2 控制台对比表
    # ── 控制台对比表 ──────────────────────────────────────────────────────
    print(f"\n{'='*65}")                                                   # 打印表头分隔线
    print(f"{'方法':<30} {'Accuracy':>9} {'F1(weighted)':>13} {'额外信息':>15}")  # 打印列名
    print(f"{'-'*65}")                                                     # 打印表头下划线
    for m in all_results:                                                  # 逐方法打印对比行
        extra = (f"threshold={m['threshold']:.2f}"                         # BiEncoder 显示阈值
                 if m["type"] == "biencoder" else "argmax")                # CrossEncoder 显示 argmax
        print(f"  {m['key']:<28} {m['accuracy']:>9.4f} {m['f1']:>13.4f} {extra:>15}")  # 格式化输出

    print(f"\n{'─'*65}")                                                   # 打印结论分隔线
    print("结论速览：")                                                    # 打印结论标题
    best_acc = max(all_results, key=lambda x: x["accuracy"])               # 找出 Accuracy 最高的方法
    best_f1  = max(all_results, key=lambda x: x["f1"])                     # 找出 F1 最高的方法
    print(f"  最高 Accuracy : {best_acc['key']} ({best_acc['accuracy']:.4f})")  # 打印最高 Accuracy
    print(f"  最高 F1       : {best_f1['key']}  ({best_f1['f1']:.4f})")    # 打印最高 F1

    # 列出不同 Loss 的 BiEncoder 对比
    bi_results = [m for m in all_results if m["type"] == "biencoder"]      # 筛出 BiEncoder 结果
    if len(bi_results) == 2:                                               # 恰好两个 BiEncoder 时对比
        a, b = bi_results                                                  # a=Cosine，b=Triplet
        delta_acc = b["accuracy"] - a["accuracy"]                          # Accuracy 差值
        delta_f1  = b["f1"] - a["f1"]                                      # F1 差值
        print(f"\n  Cosine vs Triplet (Δ):")                               # 打印对比标题
        print(f"    Accuracy: {delta_acc:+.4f}  F1: {delta_f1:+.4f}")      # 打印带符号差值
        if abs(delta_f1) < 0.01:                                           # 差距小于 0.01
            print("    → 两种 Loss 差距不大（1 epoch + 少量三元组限制了 Triplet 的优势）")  # 解释原因
        elif delta_f1 > 0:                                                 # Triplet 更好
            print("    → TripletLoss 更优，三元组对语义距离的约束更精确")  # 解释 Triplet 优势
        else:                                                              # Cosine 更好
            print("    → CosineEmbeddingLoss 更优，AFQMC 数据量下直接对标签优化更稳定")  # 解释 Cosine 优势
    #endregion

    #region 5.2.3 保存对比日志
    # ── 保存对比日志 ──────────────────────────────────────────────────────
    SKIP_KEYS = {"model", "similarities", "labels", "logits", "ckpt"}      # 不写入日志的大对象键

    def _to_py(v):
        if hasattr(v, "item"):  # numpy scalar / torch scalar            # 标量转 Python 原生类型
            return v.item()
        return v

    log = [{k: _to_py(v) for k, v in m.items() if k not in SKIP_KEYS}      # 过滤大对象并转标量
           for m in all_results]
    log_path = LOG_DIR / "method_comparison.json"                          # JSON 日志路径
    LOG_DIR.mkdir(parents=True, exist_ok=True)                             # 确保日志目录存在
    with open(log_path, "w", encoding="utf-8") as f:                       # 以 UTF-8 打开写文件
        json.dump(log, f, ensure_ascii=False, indent=2)                    # 缩进 2 保存，保留中文
    print(f"\n对比日志 → {log_path}")                                      # 打印日志路径
    #endregion

    #region 5.2.4 可视化输出
    # ── 可视化 ────────────────────────────────────────────────────────────
    plot_comparison_bar(all_results, FIG_DIR / "method_comparison_bar.png")  # 绘制准确率/F1柱状图

    bi_with_sim = [m for m in all_results if m["type"] == "biencoder" and "similarities" in m]  # 有相似度结果的 BiEncoder
    if bi_with_sim:                                                        # 有数据才画
        plot_sim_distributions(bi_with_sim, FIG_DIR / "biencoder_sim_distributions.png")  # 绘制相似度分布
    #endregion
#endregion
#endregion

#region 6. 脚本入口
if __name__ == "__main__":
    main()
#endregion
