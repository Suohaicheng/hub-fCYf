"""
下载三个中文文本匹配数据集到本地

数据集及来源：
  - AFQMC（蚂蚁金融问句匹配，~34K）    来源：clue/afqmc（HuggingFace）
  - LCQMC（口语化中文问句匹配，~238K）  来源：C-MTEB/LCQMC（HuggingFace）
  - BQ Corpus（银行金融问句匹配，~86K） 来源：FinanceMTEB/bq_corpus（HuggingFace）
                                        原始仓库无 train/val，脚本按 8:1:1 切分

所有数据集统一保存为 JSONL 格式，字段：sentence1 / sentence2 / label（0/1）

使用方式：
  python download_data.py

依赖：
  pip install datasets
"""

#region 0. 导入与全局配置
import json                                        # 标准库：JSON 序列化
import os                                          # 标准库：路径与环境变量
import random                                      # 标准库：随机打乱与固定种子
import sys                                         # 标准库：系统相关（入口保留）
import warnings                                    # 标准库：警告过滤

warnings.filterwarnings("ignore")                  # 关闭第三方库的警告输出
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # 未设置时使用 HuggingFace 国内镜像

from datasets import load_dataset                  # HuggingFace datasets：加载公开数据集

SRC_DIR = os.path.dirname(os.path.abspath(__file__))              # 当前脚本所在目录
DATA_DIR = os.path.normpath(os.path.join(SRC_DIR, "..", "data"))  # 项目根下 data 目录

random.seed(42)                                    # 固定随机种子，保证 BQ 切分可复现
#endregion


# ── 工具函数 ──────────────────────────────────────────────────────────────
#region 1. 工具函数
#region 1.1 函数：保存 JSONL 文件   【函数:save_jsonl(rows,path),return None】
def save_jsonl(rows, path):
    """将样本列表逐行写入 JSONL 文件，每行一条 JSON。"""
    with open(path, "w", encoding="utf-8") as f:   # 以 UTF-8 覆盖写打开目标文件
        for row in rows:                           # 逐条遍历样本字典
            f.write(json.dumps(row, ensure_ascii=False) + "\n")  # 保留中文，追加换行写入
#endregion


#region 1.2 函数：统一字段名   【函数:normalize_row(row),return {sentence1,sentence2,label}】
def normalize_row(row):
    """统一字段名：sentence1 / sentence2 / label（0/1 整数）"""
    s1 = (row.get("sentence1") or row.get("text1") or row.get("query") or "")          # 依次尝试常见句子1字段
    s2 = (row.get("sentence2") or row.get("text2") or row.get("candidate") or "")      # 依次尝试常见句子2字段
    # score 字段在 C-MTEB / FinanceMTEB 中就是 0/1
    label = int(row.get("label", row.get("score", 0)))                                 # 标签统一转成 int；缺省 0
    return {"sentence1": str(s1), "sentence2": str(s2), "label": label}                # 返回统一结构的样本字典
#endregion


#region 1.3 函数：打印切分统计   【函数:print_stats(rows,split,path),return None】
def print_stats(rows, split, path):
    """打印某个切分的样本数、正负样本数与输出路径。"""
    pos = sum(1 for r in rows if r["label"] == 1)   # 统计正样本数
    neg = len(rows) - pos                           # 负样本数 = 总数 - 正样本数
    print(f"  {split:12s}: {len(rows):>7,} 条  正样本 {pos:>6,}  负样本 {neg:>6,}  -> {path}")  # 打印统计信息
#endregion


#region 1.4 函数：预览 JSONL 前 n 条   【函数:preview(path,n=3),return None】
def preview(path, n=3):
    """打印 JSONL 文件前 n 条样本，便于人工检查。"""
    print(f"\n  [预览 前 {n} 条]")                  # 打印预览标题
    with open(path, encoding="utf-8") as f:         # 以 UTF-8 只读打开文件
        for i, line in enumerate(f):                # 逐行读取并计数
            if i >= n:                              # 超过预览条数则停止
                break
            r = json.loads(line)                    # 当前行解析为样本字典
            tag = "✓ 相似" if r["label"] == 1 else "✗ 不相似"  # 根据标签生成可读标记
            print(f"    [{tag}] {r['sentence1']!r}  ||  {r['sentence2']!r}")  # 打印句子对与标签
#endregion
#endregion


# ── AFQMC ─────────────────────────────────────────────────────────────────
#region 2. AFQMC 数据下载
#region 2.1 函数：下载 AFQMC 并保存为 JSONL   【函数:download_afqmc(),return None】
def download_afqmc():
    """下载 clue/afqmc，统一字段后保存 train/validation/test 三个 JSONL。"""
    print(f"\n{'='*55}")                              # 打印分隔线
    print("下载 AFQMC（clue/afqmc）...")              # 打印当前数据集名
    out_dir = os.path.join(DATA_DIR, "afqmc")         # 输出目录：data/afqmc
    os.makedirs(out_dir, exist_ok=True)               # 目录不存在则创建

    ds = load_dataset("clue", "afqmc")                # 加载 AFQMC 数据集

    split_map = {"train": "train", "validation": "validation", "test": "test"}  # 输出切分名 → 输入切分名
    for split_out, split_in in split_map.items():     # 逐切分处理
        if split_in not in ds:                        # 输入切分不存在则跳过
            print(f"  [SKIP] {split_in} 不存在")      # 打印跳过原因
            continue
        rows = [normalize_row(r) for r in ds[split_in]]  # 逐样本统一字段
        out_path = os.path.join(out_dir, f"{split_out}.jsonl")  # 输出 JSONL 路径
        save_jsonl(rows, out_path)                    # 写入 JSONL 文件
        print_stats(rows, split_out, out_path)        # 打印该切分统计

    preview(os.path.join(out_dir, "train.jsonl"))     # 预览训练集前 3 条
#endregion
#endregion


# ── LCQMC ─────────────────────────────────────────────────────────────────
#region 3. LCQMC 数据下载
#region 3.1 函数：下载 LCQMC 并保存为 JSONL   【函数:download_lcqmc(),return None】
def download_lcqmc():
    """下载 C-MTEB/LCQMC，统一字段后保存 train/validation/test 三个 JSONL。"""
    print(f"\n{'='*55}")                              # 打印分隔线
    print("下载 LCQMC（C-MTEB/LCQMC）...")            # 打印当前数据集名
    out_dir = os.path.join(DATA_DIR, "lcqmc")         # 输出目录：data/lcqmc
    os.makedirs(out_dir, exist_ok=True)               # 目录不存在则创建

    ds = load_dataset("C-MTEB/LCQMC")                 # 加载 LCQMC 数据集

    split_map = {"train": "train", "validation": "validation", "test": "test"}  # 输出切分名 → 输入切分名
    for split_out, split_in in split_map.items():     # 逐切分处理
        if split_in not in ds:                        # 输入切分不存在则跳过
            print(f"  [SKIP] {split_in} 不存在")      # 打印跳过原因
            continue
        rows = [normalize_row(r) for r in ds[split_in]]  # 逐样本统一字段
        out_path = os.path.join(out_dir, f"{split_out}.jsonl")  # 输出 JSONL 路径
        save_jsonl(rows, out_path)                    # 写入 JSONL 文件
        print_stats(rows, split_out, out_path)        # 打印该切分统计

    preview(os.path.join(out_dir, "train.jsonl"))     # 预览训练集前 3 条
#endregion
#endregion


# ── BQ Corpus ─────────────────────────────────────────────────────────────
#region 4. BQ Corpus 数据下载
#region 4.1 函数：下载 BQ 并按 8:1:1 切分   【函数:download_bq(),return None】
def download_bq():
    """下载 FinanceMTEB/bq_corpus，打乱后按 8:1:1 切分并保存。"""
    print(f"\n{'='*55}")                              # 打印分隔线
    print("下载 BQ Corpus（FinanceMTEB/bq_corpus）...")  # 打印当前数据集名
    print("  注：原始仓库无 train/val split，按 8:1:1 切分")  # 说明切分策略
    out_dir = os.path.join(DATA_DIR, "bq_corpus")     # 输出目录：data/bq_corpus
    os.makedirs(out_dir, exist_ok=True)               # 目录不存在则创建

    ds = load_dataset("FinanceMTEB/bq_corpus", split="test")  # 原始数据只在 test 切分中
    all_rows = [normalize_row(r) for r in ds]         # 全部样本统一字段
    random.shuffle(all_rows)                          # 打乱样本，保证切分随机

    n = len(all_rows)                                 # 样本总数
    n_val = n // 10                                   # 验证集约 10%
    n_test = n // 10                                  # 测试集约 10%
    splits = {
        "train": all_rows[n_val + n_test:],           # 剩余约 80% 作为训练集
        "validation": all_rows[:n_val],               # 前 10% 作为验证集
        "test": all_rows[n_val: n_val + n_test],      # 中间 10% 作为测试集
    }
    for split, rows in splits.items():                # 逐切分保存
        out_path = os.path.join(out_dir, f"{split}.jsonl")  # 输出 JSONL 路径
        save_jsonl(rows, out_path)                    # 写入 JSONL 文件
        print_stats(rows, split, out_path)            # 打印该切分统计

    preview(os.path.join(out_dir, "train.jsonl"))     # 预览训练集前 3 条
#endregion
#endregion


# ── 主流程 ────────────────────────────────────────────────────────────────
#region 5. 主流程
#region 5.1 函数：依次下载三个数据集   【函数:main(),return None】
def main():
    """依次下载 AFQMC、LCQMC、BQ Corpus 三个数据集。"""
    print(f"HF_ENDPOINT: {os.environ['HF_ENDPOINT']}")  # 打印当前 HuggingFace 镜像地址
    print(f"数据保存目录: {DATA_DIR}")                  # 打印数据保存根目录

    download_afqmc()                                    # 下载并保存 AFQMC
    download_lcqmc()                                    # 下载并保存 LCQMC
    download_bq()                                       # 下载并保存 BQ Corpus

    print("\n\n全部完成。")                             # 打印完成提示
#endregion
#endregion


#region 6. 脚本入口
if __name__ == "__main__":                              # 直接运行脚本时执行主流程
    main()
#endregion
