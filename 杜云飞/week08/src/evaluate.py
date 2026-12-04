#region 1. 环境与导入
import os
import json                                                 # 指标落盘（实验档案/回灌读取）
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")      # 避免部分平台重复加载 OpenMP 报错

import argparse                                             # 命令行参数解析
from pathlib import Path                                    # 跨平台路径处理

import matplotlib
matplotlib.use("Agg")                                       # 无界面后端，便于服务器保存图片
import matplotlib.pyplot as plt                             # 绘图
import numpy as np                                          # 数值计算
import torch                                                # PyTorch
import torch.nn.functional as F                             # 函数式 API，这里用 cosine_similarity
from sklearn.metrics import (
    accuracy_score,                                         # 准确率
    classification_report,                                  # 分类报告
    f1_score,                                               # F1
    roc_auc_score,                                          # ROC-AUC
)
from transformers import BertTokenizer                      # BERT 分词器
#endregion

#region 2. 默认路径
ROOT       = Path(__file__).parent.parent                                             # 项目根目录
DATA_DIR   = ROOT / "data" / "afqmc"                                                  # AFQMC 数据目录
BERT_PATH  = ROOT.parent.parent / "pretrain_models" / "bert-base-chinese"             # 预训练 BERT 路径
OUTPUT_DIR = ROOT / "outputs"                                                         # 输出目录
CKPT_DIR   = OUTPUT_DIR / "checkpoints"                                               # checkpoint 目录
FIG_DIR    = OUTPUT_DIR / "figures"                                                   # 图表目录
#endregion


#region 3. BiEncoder 评估
#region 3.1 函数：BiEncoder 评估与阈值搜索   【函数:eval_biencoder(model,loader,device,find_threshold,threshold),return 指标字典】
@torch.no_grad()                                             # 评估不建计算图，省显存
def eval_biencoder(model, loader, device, find_threshold=True, threshold=0.5):
    """
    BiEncoder 评估：计算每对句子的余弦相似度，然后在 val 集上搜索最优阈值。

    返回 dict：
      similarities : list[float]  每对的余弦相似度
      labels       : list[int]    真实标签
      accuracy     : float        最优阈值下的准确率
      f1           : float        最优阈值下的 F1（weighted）
      threshold    : float        最优阈值（若 find_threshold=True）
      auc          : float        ROC-AUC（不依赖阈值）
    """
    model.eval()                                             # 切换到推理模式（关闭 Dropout 等）
    all_sims, all_labels = [], []                            # 累积相似度与真实标签

    for batch in loader:                                     # 逐 batch 评估
        batch_a = {                                          # 句子 A 的模型输入
            "input_ids":      batch["input_ids_a"].to(device),        # A 的 token id：(B, L)
            "attention_mask": batch["attention_mask_a"].to(device),   # A 的注意力掩码：(B, L)
            "token_type_ids": batch["token_type_ids_a"].to(device),   # A 的句子段 id：(B, L)
        }                                                    # 结束 batch_a
        batch_b = {                                          # 句子 B 的模型输入
            "input_ids":      batch["input_ids_b"].to(device),        # B 的 token id：(B, L)
            "attention_mask": batch["attention_mask_b"].to(device),   # B 的注意力掩码：(B, L)
            "token_type_ids": batch["token_type_ids_b"].to(device),   # B 的句子段 id：(B, L)
        }                                                    # 结束 batch_b
        emb_a, emb_b = model(batch_a, batch_b)               # 双塔编码：(B, H) 与 (B, H)
        sims = F.cosine_similarity(emb_a, emb_b, dim=-1).cpu().tolist()  # 逐对余弦相似度 → list[float]
        all_sims.extend(sims)                                # 收集相似度
        all_labels.extend(batch["label"].tolist())           # 收集真实标签

    sims   = np.array(all_sims)                              # 相似度转 numpy 数组
    labels = np.array(all_labels)                            # 标签转 numpy 数组

    if find_threshold:                                       # 是否在验证集上搜阈值
        threshold = _find_best_threshold(sims, labels)       # 搜索 weighted-F1 最优阈值

    preds    = (sims >= threshold).astype(int)               # 相似度 ≥ 阈值判为 1（相似）
    accuracy = accuracy_score(labels, preds)                 # 计算准确率
    f1       = f1_score(labels, preds, average="weighted", zero_division=0)  # 加权 F1，0 除保护

    # AUC：若 labels 只有一类（如 AFQMC test 全为 0），跳过
    try:
        auc = roc_auc_score(labels, sims)                    # 用连续相似度算 ROC-AUC，与阈值无关
    except ValueError:
        auc = float("nan")                                   # 单一类别无法算 AUC，置 nan

    return {
        "similarities": all_sims,                            # 每对相似度 list[float]
        "labels":       all_labels,                          # 真实标签 list[int]
        "accuracy":     accuracy,                            # 最优阈值下准确率
        "f1":           f1,                                  # 最优阈值下 weighted-F1
        "threshold":    threshold,                           # 使用的/搜索到的阈值
        "auc":          auc,                                 # ROC-AUC
    }
#endregion

#region 3.2 函数：在 [0,1] 上搜索最优阈值   【函数:_find_best_threshold(sims,labels),return 最优阈值】
def _find_best_threshold(sims, labels):
    """枚举 [0.0, 1.0] 区间 101 个候选阈值，返回使 weighted-F1 最高的那个。"""
    best_f1, best_thresh = -1.0, 0.5                         # 记录最优 F1 与对应阈值
    for t in np.linspace(0.0, 1.0, 101):                     # 枚举 0.00,0.01,...,1.00 共 101 个阈值
        preds = (sims >= t).astype(int)                      # 按当前阈值二值化
        f1    = f1_score(labels, preds, average="weighted", zero_division=0)  # 当前阈值 weighted-F1
        if f1 > best_f1:                                     # 找到更高 F1
            best_f1    = f1                                  # 更新最优 F1
            best_thresh = t                                  # 更新最优阈值
    return float(best_thresh)                                # 返回最优阈值（float）
#endregion
#endregion


#region 4. CrossEncoder 评估
#region 4.1 函数：CrossEncoder 评估   【函数:eval_crossencoder(model,loader,device),return 指标字典】
@torch.no_grad()                                             # 评估不建计算图，省显存
def eval_crossencoder(model, loader, device):
    """
    CrossEncoder 评估：与分类任务完全一致，取 argmax 得预测标签。

    返回 dict：
      accuracy : float
      f1       : float（weighted）
      logits   : list[list[float]]
      labels   : list[int]
    """
    model.eval()                                             # 切换到推理模式
    all_logits, all_labels = [], []                          # 累积 logits 与真实标签

    for batch in loader:                                     # 逐 batch 评估
        input_ids      = batch["input_ids"].to(device)       # token id：(B, L)
        attention_mask = batch["attention_mask"].to(device)  # 注意力掩码：(B, L)
        token_type_ids = batch["token_type_ids"].to(device)  # 句子段 id：(B, L)
        labels         = batch["label"]                      # CPU 标签：(B,)

        logits = model(input_ids, attention_mask, token_type_ids).cpu()  # 前向：(B, 2)
        all_logits.extend(logits.tolist())                   # 收集 logits
        all_labels.extend(labels.tolist())                   # 收集标签

    preds    = np.argmax(all_logits, axis=1)                 # 在类别维取 argmax → 预测标签 (B,)
    labels   = np.array(all_labels)                          # 标签转数组
    accuracy = accuracy_score(labels, preds)                 # 准确率
    f1       = f1_score(labels, preds, average="weighted", zero_division=0)  # weighted-F1

    return {
        "logits":   all_logits,                              # 原始 logits list[list[float]]
        "labels":   all_labels,                              # 真实标签 list[int]
        "accuracy": accuracy,                                # 准确率
        "f1":       f1,                                      # weighted-F1
    }
#endregion
#endregion


#region 5. 可视化
#region 5.1 函数：绘制正负样本相似度分布   【函数:plot_similarity_distribution(sims,labels,threshold,save_path,title),return 无】
def plot_similarity_distribution(sims, labels, threshold, save_path, title="相似度分布"):
    """
    绘制正/负样本的余弦相似度分布直方图（BiEncoder 专属）。

    教学价值：
      - 理想情况：正样本集中在 [threshold, 1]，负样本集中在 [-1, threshold)
      - 分布重叠越少 → 模型判别能力越强
    """
    sims   = np.array(sims)                                  # 相似度转数组
    labels = np.array(labels)                                # 标签转数组

    pos_sims = sims[labels == 1]                             # 正样本相似度
    neg_sims = sims[labels == 0]                             # 负样本相似度

    fig, ax = plt.subplots(figsize=(8, 4))                   # 新建画布
    ax.hist(pos_sims, bins=50, alpha=0.6, label=f"正样本 (n={len(pos_sims)})",
            color="#2196F3", density=True)                   # 正样本密度直方图
    ax.hist(neg_sims, bins=50, alpha=0.6, label=f"负样本 (n={len(neg_sims)})",
            color="#F44336", density=True)                   # 负样本密度直方图
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5,
               label=f"最优阈值 = {threshold:.2f}")          # 画最优阈值竖线
    ax.set_xlabel("余弦相似度")                              # x 轴标签
    ax.set_ylabel("密度")                                    # y 轴标签
    ax.set_title(title)                                      # 标题
    ax.legend()                                              # 图例
    fig.tight_layout()                                       # 紧凑布局

    save_path = Path(save_path)                              # 统一成 Path
    save_path.parent.mkdir(parents=True, exist_ok=True)      # 确保父目录存在
    fig.savefig(save_path, dpi=150)                          # 保存图片
    plt.close(fig)                                           # 关闭画布释放内存
    print(f"  图表已保存 → {save_path}")                     # 打印保存路径
#endregion
#endregion


#region 6. 独立运行入口
#region 6.1 函数：解析命令行参数   【函数:parse_args(),return argparse.Namespace】
def parse_args():
    parser = argparse.ArgumentParser(description="文本匹配模型评估")  # 参数解析器
    parser.add_argument("--model_type", required=True, choices=["biencoder", "crossencoder"])  # 模型类型
    parser.add_argument("--ckpt",       required=True, type=str, help="checkpoint .pt 文件路径")  # checkpoint 路径
    parser.add_argument("--data_dir",   default=str(DATA_DIR), type=str)    # 数据目录
    parser.add_argument("--bert_path",  default=str(BERT_PATH), type=str)   # 预训练 BERT 路径
    parser.add_argument("--batch_size", default=64, type=int)               # batch 大小
    parser.add_argument("--max_length", default=64,  type=int, help="BiEncoder 单句最大长度")  # 单句最大长度
    parser.add_argument("--split",      default="validation", choices=["validation", "test"],
                        help="评估的数据集分割（AFQMC test 无正样本，建议用 validation）")  # 数据划分
    parser.add_argument("--outdir",     default="", type=str,
                        help="产物根目录（默认项目 outputs/）；批量实验时传独立目录，图与 metrics.json 都写进去")  # 产物隔离
    return parser.parse_args()                                              # 解析并返回参数
#endregion

def _save_metrics(args, metrics, n_rows):
    """把关键指标写成 metrics.json（放在 --outdir 下，没有 outdir 就不写）。

    脚本原本只把指标打到 stdout，回灌时只能靠正则去抓；
    落一份结构化结果后，实验档案才拿得到稳定字段，也便于跨 run 对比。
    """
    if not args.outdir:
        return
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    keep = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool))}
    keep.update({
        "model_type": args.model_type,
        "split": args.split,
        "n_samples": int(n_rows),
        "ckpt": str(args.ckpt),
    })
    path = out / "metrics.json"
    path.write_text(json.dumps(keep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n指标已保存 → {path}")


#region 6.2 函数：命令行主流程   【函数:main(),return 无】
def main():
    args   = parse_args()                                    # 解析命令行参数
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 优先用 GPU
    print(f"设备: {device}")                                 # 打印当前设备
    print(f"加载 checkpoint: {args.ckpt}")                   # 打印 checkpoint 路径

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)  # 加载 checkpoint
    print(f"训练信息: {ckpt.get('args', {})}")                # 打印训练参数

    tokenizer = BertTokenizer.from_pretrained(args.bert_path)  # 加载 BERT 分词器
    data_path = Path(args.data_dir) / f"{args.split}.jsonl"    # 数据文件路径

    if args.outdir:                                          # 产物隔离：图与指标都落到指定目录
        global FIG_DIR
        FIG_DIR = Path(args.outdir).resolve() / "fig"

    FIG_DIR.mkdir(parents=True, exist_ok=True)                # 确保图表目录存在

    if args.model_type == "biencoder":                       # 分支：BiEncoder
        from model import build_biencoder                    # 延迟导入，避免无关依赖
        from dataset import PairDataset                      # 句子对数据集
        from torch.utils.data import DataLoader              # 数据加载器

        saved_args = ckpt.get("args", {})                    # 读取保存的训练参数
        model = build_biencoder(
            bert_path=args.bert_path,
            pool=saved_args.get("pool", "mean"),             # 池化方式，默认 mean
            num_hidden_layers=saved_args.get("num_hidden_layers"),  # 可选的层数裁剪
        ).to(device)                                         # 模型搬到设备
        model.load_state_dict(ckpt["state_dict"])            # 加载权重

        ds     = PairDataset(data_path, tokenizer, args.max_length)  # 句子对数据集
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)  # 关闭 shuffle 评估

        metrics = eval_biencoder(model, loader, device)      # 运行评估
        print(f"\n{'='*50}")                                 # 分隔线
        print(f"BiEncoder 评估结果（{args.split}，{len(ds)} 条）")  # 打印基本信息
        print(f"  最优阈值: {metrics['threshold']:.2f}")     # 阈值
        print(f"  Accuracy: {metrics['accuracy']:.4f}")      # 准确率
        print(f"  F1      : {metrics['f1']:.4f}")            # F1
        print(f"  AUC     : {metrics['auc']:.4f}")           # AUC

        plot_similarity_distribution(
            metrics["similarities"], metrics["labels"], metrics["threshold"],
            save_path=FIG_DIR / f"biencoder_{args.split}_sim_dist.png",
            title=f"BiEncoder 相似度分布（{args.split}）",
        )                                                    # 保存相似度分布图

        # 打印分类报告
        preds = (np.array(metrics["similarities"]) >= metrics["threshold"]).astype(int)  # 按最优阈值二值化
        print(f"\n{classification_report(metrics['labels'], preds, target_names=['不相似', '相似'])}")  # 分类报告
        _save_metrics(args, metrics, len(ds))                # 落盘指标（仅 --outdir 时）

    elif args.model_type == "crossencoder":                  # 分支：CrossEncoder
        from model import build_crossencoder                 # 延迟导入，避免无关依赖
        from dataset import CrossEncoderDataset              # 句对拼接数据集
        from torch.utils.data import DataLoader              # 数据加载器

        saved_args = ckpt.get("args", {})                    # 读取保存的训练参数
        model = build_crossencoder(
            bert_path=args.bert_path,
            num_hidden_layers=saved_args.get("num_hidden_layers"),  # 可选的层数裁剪
        ).to(device)                                         # 模型搬到设备
        model.load_state_dict(ckpt["state_dict"])            # 加载权重

        ds     = CrossEncoderDataset(data_path, tokenizer, max_length=128)  # 句对拼接数据集
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)  # 评估 loader

        metrics = eval_crossencoder(model, loader, device)   # 运行评估
        print(f"\n{'='*50}")                                 # 分隔线
        print(f"CrossEncoder 评估结果（{args.split}，{len(ds)} 条）")  # 打印基本信息
        print(f"  Accuracy: {metrics['accuracy']:.4f}")      # 准确率
        print(f"  F1      : {metrics['f1']:.4f}")            # F1

        preds = np.argmax(metrics["logits"], axis=1)         # argmax 得预测
        print(f"\n{classification_report(metrics['labels'], preds, target_names=['不相似', '相似'])}")  # 分类报告
        _save_metrics(args, metrics, len(ds))                # 落盘指标（仅 --outdir 时）
#endregion

#region 6.3 主入口：独立运行时执行 main
if __name__ == "__main__":
    main()                                                   # 执行主流程
#endregion
#endregion
