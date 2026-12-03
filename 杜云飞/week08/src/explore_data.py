"""
AFQMC 数据集探索与可视化

教学重点：
  1. 文本匹配数据的结构——sentence pair + binary label，与分类任务的本质区别
  2. 类别不均衡（~31% 正例）——实际业务中"不同义"的问题对比"同义"更多见
  3. 句子长度分布——BERT max_length 截断阈值的选择依据
  4. 正/负样本的长度差异——是否存在"长句倾向于不相似"的捷径（shortcut）
  5. Token 数 vs 字符数——BERT 中文字节对编码的粒度

使用方式：
  python explore_data.py
  python explore_data.py --data_dir ../data/afqmc --output_dir ../outputs/figures

依赖：
  pip install matplotlib transformers
"""

#region 1. 导入库与全局配置
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # 避免部分环境 OpenMP 重复加载报错

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 使用无界面后端，服务器上也能保存图片
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from transformers import BertTokenizer

# ── 默认路径 ──────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent                # 项目根目录
DATA_DIR   = ROOT / "data" / "afqmc"                     # AFQMC 数据目录
BERT_PATH  = ROOT.parent.parent / "pretrain_models" / "bert-base-chinese"  # 预训练 BERT 路径
OUTPUT_DIR = ROOT / "outputs" / "figures"                # 图表输出目录

# 中文字体（matplotlib 默认不支持中文）
_CN_FONT = None                                           # 模块级中文字体缓存
def _get_font():
    """获取支持中文的字体；找不到系统字体时回退 matplotlib 默认字体。"""
    global _CN_FONT                                       # 声明使用模块级缓存变量
    if _CN_FONT is None:                                  # 首次调用时才查找字体
        try:
            font_path = next(
                p for p in fm.findSystemFonts()           # 遍历系统字体路径
                if any(k in p.lower() for k in ("simhei", "msyh", "simsun", "notosans"))
            )
            _CN_FONT = fm.FontProperties(fname=font_path)  # 用找到的字体路径创建字体对象
        except StopIteration:
            _CN_FONT = fm.FontProperties()                # 找不到常见中文字体时回退默认字体
    return _CN_FONT                                       # 返回字体对象
#endregion

#region 2. 函数：读取 JSONL 文件   【函数:load_jsonl(path),return 样本 dict 列表】
def load_jsonl(path):
    """读取 JSONL 文件并返回样本 dict 列表。"""
    rows = []                                             # 空列表，装解析后的样本行
    with open(path, encoding="utf-8") as f:               # 以 UTF-8 打开 JSONL 文件
        for line in f:                                    # 逐行读取原始文本
            line = line.strip()                           # 去掉首尾空白与换行符
            if line:                                      # 跳过空行
                rows.append(json.loads(line))             # 每行 JSON 字符串 → dict，追加到 rows
    return rows                                           # 返回样本 dict 列表
#endregion


# ── 图 1：标签分布 ────────────────────────────────────────────────────────
#region 3. 图 1：标签分布   【函数:plot_label_distribution(splits_data,output_dir)】
def plot_label_distribution(splits_data, output_dir):
    """绘制各 split 的标签分布柱状图，并保存到 output_dir。"""
    fig, axes = plt.subplots(1, len(splits_data), figsize=(10, 4)) # 按 split 数量创建横向子图
    if len(splits_data) == 1:                                      # 只有一个 split 时 axes 不是列表
        axes = [axes]                                              # 统一成列表方便遍历

    fp = _get_font()                                               # 获取中文字体对象
    for ax, (split_name, rows) in zip(axes, splits_data.items()):  # 逐个 split 绘制子图
        labels = [r["label"] for r in rows]                        # 取出该 split 的所有标签
        cnt = Counter(labels)                                      # 统计 0/1 标签出现次数
        counts = [cnt.get(0, 0), cnt.get(1, 0)]                    # 按 [负例, 正例] 顺序取数量
        bars = ax.bar(["不相似 (0)", "相似 (1)"], counts,
                      color=["#F44336", "#2196F3"], width=0.5)     # 红色负例、蓝色正例柱状图
        for bar, c in zip(bars, counts):                           # 给每根柱子标注数量与百分比
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                    f"{c}\n({c/len(rows)*100:.1f}%)", ha="center", va="bottom",
                    fontproperties=fp, fontsize=9)
        ax.set_title(f"{split_name}（{len(rows):,} 条）", fontproperties=fp)  # 子图标题含 split 与条数
        ax.set_ylabel("数量", fontproperties=fp)                   # y 轴含义
        ax.tick_params(axis="x", labelsize=9)                      # 缩小 x 轴刻度字体

    fig.suptitle("AFQMC 标签分布（正例约 31%，负例约 69%）", fontproperties=fp,
                 fontsize=12, y=1.02)                              # 整张图的总标题
    fig.tight_layout()                                             # 自动调整子图间距
    save_path = output_dir / "label_distribution.png"              # 标签分布图保存路径
    fig.savefig(save_path, dpi=150, bbox_inches="tight")           # 保存图片，裁剪多余白边
    plt.close(fig)                                                 # 关闭图像释放内存
    print(f"  图表已保存 → {save_path}")                           # 打印保存结果
#endregion


# ── 图 2：句子字符长度分布 ────────────────────────────────────────────────
#region 4. 图 2：句子字符长度分布   【函数:plot_char_length(rows,output_dir)】
def plot_char_length(rows, output_dir):
    """绘制 train 中正/负样本的句子字符长度分布，并打印分位数覆盖率。"""
    pos_rows = [r for r in rows if r["label"] == 1]                # 正样本（相似）列表
    neg_rows = [r for r in rows if r["label"] == 0]                # 负样本（不相似）列表

    def lens(rs):
        """收集一组样本中 sentence1 与 sentence2 的字符长度。"""
        return [len(r["sentence1"]) for r in rs] + [len(r["sentence2"]) for r in rs]  # 两句话长度拼接

    pos_lens = lens(pos_rows)                                      # 正样本句子字符长度
    neg_lens = lens(neg_rows)                                      # 负样本句子字符长度

    fp = _get_font()                                               # 获取中文字体对象
    fig, ax = plt.subplots(figsize=(8, 4))                         # 创建单张图
    ax.hist(pos_lens, bins=40, alpha=0.6, label="正样本（相似）",
            color="#2196F3", density=True)                         # 正样本长度直方图，按密度归一化
    ax.hist(neg_lens, bins=40, alpha=0.6, label="负样本（不相似）",
            color="#F44336", density=True)                         # 负样本长度直方图
    ax.axvline(32, color="black", linestyle="--", linewidth=1,
               label="max_length=32")                              # 标出 32 截断阈值
    ax.axvline(64, color="gray", linestyle="--", linewidth=1,
               label="max_length=64")                              # 标出 64 截断阈值
    ax.set_xlabel("句子字符长度", fontproperties=fp)                # x 轴含义
    ax.set_ylabel("密度", fontproperties=fp)                       # y 轴含义
    ax.set_title("正/负样本句子长度分布（train）", fontproperties=fp)  # 图标题
    ax.legend(prop=fp)                                              # 显示图例并应用字体
    fig.tight_layout()                                              # 自动调整布局

    save_path = output_dir / "char_length_distribution.png"        # 字符长度分布图保存路径
    fig.savefig(save_path, dpi=150)                                # 保存图片
    plt.close(fig)                                                 # 关闭图像释放内存
    print(f"  图表已保存 → {save_path}")                           # 打印保存结果

    all_lens = [len(r["sentence1"]) for r in rows] + [len(r["sentence2"]) for r in rows]  # 全部句子长度
    print(f"  字符长度统计（train 全部句子）：")                    # 打印统计标题
    print(f"    均值={np.mean(all_lens):.1f}  中位数={np.median(all_lens):.0f}  "
          f"P95={np.percentile(all_lens, 95):.0f}  最长={max(all_lens)}")  # 均值/中位数/P95/最长
    for threshold in [32, 48, 64, 96]:                             # 逐个候选截断长度计算覆盖率
        cover = sum(1 for l in all_lens if l <= threshold) / len(all_lens) * 100  # 不超过阈值的比例
        print(f"    max_length={threshold:3d} 覆盖率: {cover:.1f}%")  # 打印覆盖率
#endregion


# ── 图 3：Token 数分布（BERT Tokenizer） ─────────────────────────────────
#region 5. 图 3：Token 数分布   【函数:plot_token_length(rows,tokenizer,output_dir)】
def plot_token_length(rows, tokenizer, output_dir):
    """用 BERT Tokenizer 统计 train 前 5000 条句子的 Token 长度并绘图。"""
    print("  计算 Token 长度（需要 tokenize，稍慢...）")           # 提示耗时
    token_lens = []                                                # 收集所有单句 Token 长度
    for r in rows[:5000]:  # 取前 5000 条避免太慢                # 只取前 5000 条控制耗时
        t1 = len(tokenizer.tokenize(r["sentence1"]))               # sentence1 的 Token 数
        t2 = len(tokenizer.tokenize(r["sentence2"]))               # sentence2 的 Token 数
        token_lens.extend([t1, t2])                                # 两句话 Token 数都加入列表

    fp = _get_font()                                               # 获取中文字体对象
    fig, ax = plt.subplots(figsize=(8, 4))                         # 创建单张图
    ax.hist(token_lens, bins=40, color="#4CAF50", alpha=0.8, density=True)  # Token 长度密度直方图
    ax.axvline(np.mean(token_lens), color="red", linestyle="-",
               label=f"均值={np.mean(token_lens):.1f}")             # 标出均值线
    ax.axvline(np.percentile(token_lens, 95), color="orange", linestyle="--",
               label=f"P95={np.percentile(token_lens, 95):.0f}")    # 标出 P95 线
    ax.set_xlabel("单句 Token 数（不含 [CLS]/[SEP]）", fontproperties=fp)  # x 轴含义
    ax.set_ylabel("密度", fontproperties=fp)                       # y 轴含义
    ax.set_title("单句 Token 数分布（train 前 5000 条）", fontproperties=fp)  # 图标题
    ax.legend(prop=fp)                                             # 显示图例并应用字体
    fig.tight_layout()                                             # 自动调整布局

    save_path = output_dir / "token_length_distribution.png"       # Token 长度分布图保存路径
    fig.savefig(save_path, dpi=150)                                # 保存图片
    plt.close(fig)                                                 # 关闭图像释放内存
    print(f"  图表已保存 → {save_path}")                           # 打印保存结果
    print(f"  Token 长度：均值={np.mean(token_lens):.1f}  "
          f"P95={np.percentile(token_lens, 95):.0f}  最长={max(token_lens)}")  # 打印 Token 统计
#endregion


# ── 图 4：正/负样本长度差（捷径检测） ────────────────────────────────────
#region 6. 图 4：正/负样本长度差   【函数:plot_length_diff(rows,output_dir)】
def plot_length_diff(rows, output_dir):
    """
    检测长度差是否可作为"判别捷径"：
    若正样本句子长度差 << 负样本，则模型可能学到"长度接近 → 相似"这个捷径。
    教学价值：启发学生思考数据集偏差对模型泛化的影响。
    """
    pos_diffs = [abs(len(r["sentence1"]) - len(r["sentence2"]))
                 for r in rows if r["label"] == 1]                 # 正样本两句长度差的绝对值
    neg_diffs = [abs(len(r["sentence1"]) - len(r["sentence2"]))
                 for r in rows if r["label"] == 0]                 # 负样本两句长度差的绝对值

    fp = _get_font()                                               # 获取中文字体对象
    fig, ax = plt.subplots(figsize=(8, 4))                         # 创建单张图
    ax.hist(pos_diffs, bins=30, alpha=0.6, label=f"正样本 均值={np.mean(pos_diffs):.1f}",
            color="#2196F3", density=True)                         # 正样本长度差直方图
    ax.hist(neg_diffs, bins=30, alpha=0.6, label=f"负样本 均值={np.mean(neg_diffs):.1f}",
            color="#F44336", density=True)                         # 负样本长度差直方图
    ax.set_xlabel("|len(s1) - len(s2)| 字符数", fontproperties=fp)  # x 轴含义
    ax.set_ylabel("密度", fontproperties=fp)                       # y 轴含义
    ax.set_title("正/负样本句子长度差分布（length bias 检测）", fontproperties=fp)  # 图标题
    ax.legend(prop=fp)                                             # 显示图例并应用字体
    fig.tight_layout()                                             # 自动调整布局

    save_path = output_dir / "length_diff_distribution.png"        # 长度差分布图保存路径
    fig.savefig(save_path, dpi=150)                                # 保存图片
    plt.close(fig)                                                 # 关闭图像释放内存
    print(f"  图表已保存 → {save_path}")                           # 打印保存结果
    print(f"  长度差：正样本均值={np.mean(pos_diffs):.1f}  负样本均值={np.mean(neg_diffs):.1f}")  # 打印均值对比
    if np.mean(pos_diffs) < np.mean(neg_diffs) * 0.7:              # 正样本长度差明显更小则提示风险
        print("  ⚠️  正样本长度差明显更小，存在 length bias 风险")   # 输出风险提示
    else:
        print("  ✓ 正/负样本长度差接近，无明显 length bias")       # 输出无风险提示
#endregion


# ── 控制台统计输出 ────────────────────────────────────────────────────────
#region 7. 控制台统计输出   【函数:print_stats(name,rows)】
def print_stats(name, rows):
    """打印单个 split 的标签、长度统计与少量样例。"""
    labels  = [r["label"] for r in rows]                           # 该 split 的所有标签
    cnt     = Counter(labels)                                      # 标签计数
    s1_lens = [len(r["sentence1"]) for r in rows]                  # sentence1 字符长度列表
    s2_lens = [len(r["sentence2"]) for r in rows]                  # sentence2 字符长度列表
    all_lens = s1_lens + s2_lens                                   # 两句长度合并统计

    print(f"\n{'='*50}")                                           # 打印分隔线
    print(f"【{name}】共 {len(rows):,} 条")                        # 打印 split 名称与条数
    print(f"{'='*50}")                                             # 打印分隔线

    n_pos = cnt.get(1, 0)                                          # 正样本数量
    n_neg = cnt.get(0, 0)                                          # 负样本数量
    n_unlabeled = sum(v for k, v in cnt.items() if k not in (0, 1))  # 非 0/1 标签数量
    if n_unlabeled:
        # AFQMC 竞赛测试集标签为 -1（未公开），不计入正/负统计
        print(f"  标签未公开（CLUE 竞赛格式）: {n_unlabeled:>6,} 条  —— 仅供参考，不用于评估")  # 测试集无标签提示
    else:
        print(f"  正样本（相似）  : {n_pos:>6,} ({n_pos/len(rows)*100:.1f}%)")  # 正样本数量与占比
        print(f"  负样本（不相似）: {n_neg:>6,} ({n_neg/len(rows)*100:.1f}%)")  # 负样本数量与占比
        print(f"  不均衡比 (neg/pos): {n_neg/max(n_pos, 1):.1f}x")  # 负正比，避免除零
    print(f"  句子字符长度 — 均值={np.mean(all_lens):.1f}  中位数={np.median(all_lens):.0f}  "
          f"P95={np.percentile(all_lens, 95):.0f}  最长={max(all_lens)}")  # 长度统计
    print(f"  示例正样本：")                                        # 正样本样例标题
    for r in [r for r in rows if r["label"] == 1][:2]:             # 取前两条正样本
        print(f"    ✓  {r['sentence1']!r}  ||  {r['sentence2']!r}")  # 打印正样本句子对
    print(f"  示例负样本：")                                        # 负样本样例标题
    for r in [r for r in rows if r["label"] == 0][:2]:             # 取前两条负样本
        print(f"    ✗  {r['sentence1']!r}  ||  {r['sentence2']!r}")  # 打印负样本句子对
#endregion


# ── 主流程 ────────────────────────────────────────────────────────────────
#region 8. 主流程   【函数:parse_args(),main()】
def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="AFQMC 数据集探索")  # 创建参数解析器
    parser.add_argument("--data_dir",   default=str(DATA_DIR),   type=Path)  # 数据目录参数
    parser.add_argument("--bert_path",  default=str(BERT_PATH),  type=str)   # BERT 路径参数
    parser.add_argument("--output_dir", default=str(OUTPUT_DIR), type=Path)  # 图表输出目录参数
    parser.add_argument("--skip_token", action="store_true", help="跳过 Token 长度分析（较慢）")  # 跳过 Token 分析开关
    return parser.parse_args()                                     # 返回解析后的参数对象


def main():
    """主流程：读取数据、打印统计、生成图表。"""
    args = parse_args()                                            # 解析命令行参数
    args.output_dir.mkdir(parents=True, exist_ok=True)             # 创建输出目录，已存在也不报错

    splits = {}                                                    # 保存 split 名称 → 样本列表
    for split in ["train", "validation", "test"]:                  # 依次尝试读取三个 split
        path = args.data_dir / f"{split}.jsonl"                    # 构造当前 split 的 JSONL 路径
        if path.exists():                                          # 文件存在才读取
            splits[split] = load_jsonl(path)                       # 读取并保存该 split

    for name, rows in splits.items():                              # 遍历已读取的 split
        print_stats(name, rows)                                    # 打印该 split 的统计信息

    train_rows = splits.get("train", [])                           # 取出 train 样本，缺失则为空列表
    if not train_rows:                                             # train 不存在则无法继续画图
        print("train.jsonl 不存在，请先运行 download_data.py")     # 提示先下载数据
        return                                                     # 直接结束

    print(f"\n{'='*50}")                                           # 打印分隔线
    print("生成可视化图表...")                                     # 提示开始生成图表

    plot_label_distribution(splits, args.output_dir)               # 图 1：标签分布
    plot_char_length(train_rows, args.output_dir)                  # 图 2：字符长度分布
    plot_length_diff(train_rows, args.output_dir)                  # 图 4：长度差分布

    if not args.skip_token:                                        # 未跳过时才做 Token 分析
        tokenizer = BertTokenizer.from_pretrained(args.bert_path)  # 加载 BERT Tokenizer
        plot_token_length(train_rows, tokenizer, args.output_dir)  # 图 3：Token 数分布

    print(f"\n所有图表已保存至 → {args.output_dir}")                # 打印最终输出目录


if __name__ == "__main__":
    main()                                                         # 直接运行脚本时执行主流程
#endregion
