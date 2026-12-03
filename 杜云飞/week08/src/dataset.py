#region 0. 导入库   【依赖:torch, transformers】
"""
文本匹配数据集类

教学重点：
  1. PairDataset — 句对数据集，用于 CosineEmbeddingLoss 训练和评估
  2. TripletDataset — 三元组数据集，用于 TripletLoss 训练
     离线构建方式：从正样本对出发，为每个 anchor 查找负样本
  3. CrossEncoderDataset — 交互型数据集，句对拼接为单序列送入 BERT

使用方式：
  from dataset import PairDataset, TripletDataset, CrossEncoderDataset, build_pair_loaders

依赖：
  pip install torch transformers
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

random.seed(42)                                    # 固定随机种子，保证离线负采样可复现
#endregion


# ── 工具函数 ──────────────────────────────────────────────────────────────

#region 1. 工具函数
#region 1.1 函数：读取 JSONL 文件   【函数:load_jsonl(path),return 样本列表】
def load_jsonl(path):
    """读取 JSONL 文件：逐行解析，跳过空行，返回样本字典列表。"""
    rows = []                                      # 空列表，装所有样本
    with open(path, encoding="utf-8") as f:        # 以 UTF-8 打开 JSONL 文件
        for line in f:                             # 逐行读取
            line = line.strip()                    # 去掉首尾空白/换行
            if line:                               # 跳过空行
                rows.append(json.loads(line))      # 解析 JSON 并追加到 rows
    return rows                                    # 返回样本列表
#endregion

#region 1.2 函数：单句编码   【函数:encode_single(tokenizer,text,max_length),return 定长张量字典】
def encode_single(tokenizer, text, max_length):
    """单句 → 定长张量字典：input_ids/attention_mask/token_type_ids，形状均为 (L,)。"""
    enc = tokenizer(
        text,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )                                              # 编码单句：截断 + 补 PAD 到 max_length
    return {
        "input_ids":      enc["input_ids"].squeeze(0),        # (1,L) → (L,) 词 ID
        "attention_mask": enc["attention_mask"].squeeze(0),   # (1,L) → (L,) 1=真实 token，0=PAD
        "token_type_ids": enc["token_type_ids"].squeeze(0),   # (1,L) → (L,) 句子段 ID
    }                                              # 返回单句张量字典
#endregion
#endregion


# ── PairDataset ───────────────────────────────────────────────────────────

#region 2. PairDataset
#region 2.1 类：PairDataset   【样本:(sentence1,sentence2,label)】
class PairDataset(Dataset):
    """
    句对数据集：每个样本是 (sentence1, sentence2, label)

    用途：
      - CosineEmbeddingLoss 训练（label 0/1 在训练脚本中转为 -1/+1）
      - 评估时计算余弦相似度分布

    参数：
      data_path  : JSONL 文件路径，字段 sentence1 / sentence2 / label
      tokenizer  : HuggingFace tokenizer
      max_length : 单句最大 token 数
    """

    def __init__(self, data_path, tokenizer, max_length=64):
        self.rows = load_jsonl(data_path)           # 读取 JSONL 样本列表
        self.tokenizer = tokenizer                  # 保存 HuggingFace tokenizer
        self.max_length = max_length                # 单句最大 token 数

    def __len__(self):
        return len(self.rows)                       # 样本总数

    def __getitem__(self, idx):
        r = self.rows[idx]                          # 取第 idx 条原始样本
        enc_a = encode_single(self.tokenizer, r["sentence1"], self.max_length)  # 编码 sentence1 → 定长字典
        enc_b = encode_single(self.tokenizer, r["sentence2"], self.max_length)  # 编码 sentence2 → 定长字典
        return {
            "input_ids_a":      enc_a["input_ids"],        # 句子 A 的词 ID，形状 (L,)
            "attention_mask_a": enc_a["attention_mask"],   # 句子 A 的 mask，形状 (L,)
            "token_type_ids_a": enc_a["token_type_ids"],   # 句子 A 的段 ID，形状 (L,)
            "input_ids_b":      enc_b["input_ids"],        # 句子 B 的词 ID，形状 (L,)
            "attention_mask_b": enc_b["attention_mask"],   # 句子 B 的 mask，形状 (L,)
            "token_type_ids_b": enc_b["token_type_ids"],   # 句子 B 的段 ID，形状 (L,)
            "label": torch.tensor(r["label"], dtype=torch.long),  # 句对标签，标量 long
        }                                           # 返回单条句对样本字典
#endregion
#endregion


# ── TripletDataset ────────────────────────────────────────────────────────

#region 3. TripletDataset
#region 3.1 类：TripletDataset   【样本:(anchor,positive,negative)】
class TripletDataset(Dataset):
    """
    三元组数据集：每个样本是 (anchor, positive, negative)

    构建逻辑（离线静态构建）：
      1. 扫描所有正样本对 label=1，得到 (anchor=s1, positive=s2)
      2. 为每个 anchor 收集其配对的负样本（同一 s1 出现在 label=0 对中的 s2）
      3. 若 anchor 无自身负样本，从全局负样本池随机选取
      → 最终 triplet 数量 ≈ 正样本对数量（AFQMC 约 10K 条）

    教学说明：
      这是"离线随机负采样"策略，简单但效果基础。
      进阶做法是"在线难负样本挖掘"（Online Hard Negative Mining）：
      同一 batch 内，选余弦相似度最高的非正例对作为负样本。

    参数：
      data_path  : JSONL 文件路径
      tokenizer  : HuggingFace tokenizer
      max_length : 单句最大 token 数
    """

    def __init__(self, data_path, tokenizer, max_length=64):
        self.tokenizer = tokenizer                  # 保存 HuggingFace tokenizer
        self.max_length = max_length                # 单句最大 token 数
        self.triplets = self._build_triplets(load_jsonl(data_path))  # 离线构建三元组列表

    #region 3.2 方法：离线构建三元组   【函数:_build_triplets(rows),return 三元组列表】
    def _build_triplets(self, rows):
        """从句对样本离线构建三元组：正样本对 → anchor/positive，再查负样本。"""
        # 为每个句子建立"其负样本列表"索引
        neg_by_sent = defaultdict(list)             # 句子 → 负样本句子列表
        all_sents = set()                           # 全局句子集合，用于兜底负采样
        for r in rows:                              # 逐条扫描句对样本
            all_sents.add(r["sentence1"])           # 收集 sentence1
            all_sents.add(r["sentence2"])           # 收集 sentence2
            if r["label"] == 0:                     # 仅负样本对贡献负样本关系
                neg_by_sent[r["sentence1"]].append(r["sentence2"])  # s1 → s2 作为负样本
                neg_by_sent[r["sentence2"]].append(r["sentence1"])  # s2 → s1 作为负样本

        global_pool = list(all_sents)               # 全局句子池，list 支持 random.choice

        triplets = []                               # 装所有三元组
        for r in rows:                              # 逐条扫描句对样本
            if r["label"] != 1:                     # 只从正样本对出发
                continue
            anchor = r["sentence1"]                 # anchor = 正样本对的 sentence1
            positive = r["sentence2"]               # positive = 正样本对的 sentence2

            negs = neg_by_sent.get(anchor, [])      # 查 anchor 自身的负样本列表
            if negs:                                # 有自身负样本则随机选一个
                negative = random.choice(negs)
            else:
                # anchor 没有自身的负样本 → 从全局随机选
                negative = anchor                   # 先占位，下面循环直到不是 anchor/positive
                while negative in (anchor, positive):  # 避免负样本等于 anchor 或 positive
                    negative = random.choice(global_pool)

            triplets.append((anchor, positive, negative))  # 追加一个三元组

        print(f"  TripletDataset: 构建 {len(triplets):,} 个三元组")  # 打印构建的三元组数量
        return triplets                             # 返回三元组列表
    #endregion

    def __len__(self):
        return len(self.triplets)                   # 三元组总数

    def __getitem__(self, idx):
        anchor, positive, negative = self.triplets[idx]  # 取第 idx 个三元组
        enc_a = encode_single(self.tokenizer, anchor, self.max_length)    # 编码 anchor → 定长字典
        enc_p = encode_single(self.tokenizer, positive, self.max_length)  # 编码 positive → 定长字典
        enc_n = encode_single(self.tokenizer, negative, self.max_length)  # 编码 negative → 定长字典
        return {
            "input_ids_a":      enc_a["input_ids"],        # anchor 的词 ID，形状 (L,)
            "attention_mask_a": enc_a["attention_mask"],   # anchor 的 mask，形状 (L,)
            "token_type_ids_a": enc_a["token_type_ids"],   # anchor 的段 ID，形状 (L,)
            "input_ids_p":      enc_p["input_ids"],        # positive 的词 ID，形状 (L,)
            "attention_mask_p": enc_p["attention_mask"],   # positive 的 mask，形状 (L,)
            "token_type_ids_p": enc_p["token_type_ids"],   # positive 的段 ID，形状 (L,)
            "input_ids_n":      enc_n["input_ids"],        # negative 的词 ID，形状 (L,)
            "attention_mask_n": enc_n["attention_mask"],   # negative 的 mask，形状 (L,)
            "token_type_ids_n": enc_n["token_type_ids"],   # negative 的段 ID，形状 (L,)
        }                                           # 返回单条三元组样本字典
#endregion
#endregion


# ── CrossEncoderDataset ───────────────────────────────────────────────────

#region 4. CrossEncoderDataset
#region 4.1 类：CrossEncoderDataset   【样本:sentence1+sentence2 拼接为单序列】
class CrossEncoderDataset(Dataset):
    """
    交互型数据集：sentence1 与 sentence2 拼接为单序列

    BERT tokenizer 自动生成：
      [CLS] sentence1 [SEP] sentence2 [SEP]
      token_type_ids: 0000...0  1111...1

    教学对比：
      相比 BiEncoder（两路独立编码），CrossEncoder 让两句在每一层都交互，
      表达能力更强，但无法预计算句向量，推理时每对都要过一次 BERT。

    参数：
      data_path  : JSONL 文件路径
      tokenizer  : HuggingFace tokenizer
      max_length : 句对总最大 token 数（两句拼接后）
    """

    def __init__(self, data_path, tokenizer, max_length=128):
        self.rows = load_jsonl(data_path)           # 读取 JSONL 样本列表
        self.tokenizer = tokenizer                  # 保存 HuggingFace tokenizer
        self.max_length = max_length                # 句对拼接后的最大 token 数

    def __len__(self):
        return len(self.rows)                       # 样本总数

    def __getitem__(self, idx):
        r = self.rows[idx]                          # 取第 idx 条原始样本
        enc = self.tokenizer(
            r["sentence1"],
            r["sentence2"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )                                           # 两句拼接编码：截断 + 补 PAD 到 max_length
        return {
            "input_ids":      enc["input_ids"].squeeze(0),        # (1,L) → (L,) 拼接词 ID
            "attention_mask": enc["attention_mask"].squeeze(0),   # (1,L) → (L,) 1=真实 token，0=PAD
            "token_type_ids": enc["token_type_ids"].squeeze(0),   # (1,L) → (L,) 段 ID：前句 0 后句 1
            "label": torch.tensor(r["label"], dtype=torch.long),  # 句对标签，标量 long
        }                                           # 返回单条交互型样本字典
#endregion
#endregion


# ── DataLoader 工厂函数 ───────────────────────────────────────────────────

#region 5. DataLoader 工厂函数
#region 5.1 函数：构建 BiEncoder 句对 DataLoader   【函数:build_pair_loaders(...),return train/val/test loader】
def build_pair_loaders(data_dir, tokenizer, max_length=64, batch_size=32):
    """
    为 BiEncoder（CosineEmbeddingLoss / 评估）构建 train/val/test DataLoader。
    注意：AFQMC test 集无正样本标签，实际评估用 val。
    """
    data_dir = Path(data_dir)                       # 转成 Path，便于 / 拼接文件名
    train_ds = PairDataset(data_dir / "train.jsonl", tokenizer, max_length)        # 训练集句对
    val_ds = PairDataset(data_dir / "validation.jsonl", tokenizer, max_length)     # 验证集句对
    test_ds = PairDataset(data_dir / "test.jsonl", tokenizer, max_length)          # 测试集句对

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)   # 训练 loader：打乱
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)      # 验证 loader：不打乱
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)    # 测试 loader：不打乱

    print(f"  train : {len(train_ds):>7,} 条, {len(train_loader):>5} batch")  # 打印训练集条数与 batch 数
    print(f"  val   : {len(val_ds):>7,} 条, {len(val_loader):>5} batch")      # 打印验证集条数与 batch 数
    print(f"  test  : {len(test_ds):>7,} 条, {len(test_loader):>5} batch  (AFQMC test 无正样本，仅供参考)")  # 打印测试集信息
    return train_loader, val_loader, test_loader    # 返回三个 DataLoader
#endregion

#region 5.2 函数：构建 TripletLoss 训练 DataLoader   【函数:build_triplet_loader(...),return train/val loader】
def build_triplet_loader(data_dir, tokenizer, max_length=64, batch_size=32):
    """为 TripletLoss 训练构建 DataLoader，val/test 仍用 PairDataset。"""
    data_dir = Path(data_dir)                       # 转成 Path，便于 / 拼接文件名
    train_ds = TripletDataset(data_dir / "train.jsonl", tokenizer, max_length)     # 训练集三元组
    val_ds = PairDataset(data_dir / "validation.jsonl", tokenizer, max_length)     # 验证集仍用句对

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)   # 训练 loader：打乱
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)      # 验证 loader：不打乱

    print(f"  triplet train : {len(train_ds):>7,} 三元组, {len(train_loader):>5} batch")  # 打印三元组训练集信息
    print(f"  val (pair)    : {len(val_ds):>7,} 对,     {len(val_loader):>5} batch")      # 打印句对验证集信息
    return train_loader, val_loader                 # 返回训练与验证 DataLoader
#endregion

#region 5.3 函数：构建 CrossEncoder DataLoader   【函数:build_crossencoder_loaders(...),return train/val/test loader】
def build_crossencoder_loaders(data_dir, tokenizer, max_length=128, batch_size=32):
    """为 CrossEncoder 构建 train/val/test DataLoader。"""
    data_dir = Path(data_dir)                       # 转成 Path，便于 / 拼接文件名
    train_ds = CrossEncoderDataset(data_dir / "train.jsonl", tokenizer, max_length)        # 训练集交互型样本
    val_ds = CrossEncoderDataset(data_dir / "validation.jsonl", tokenizer, max_length)     # 验证集交互型样本
    test_ds = CrossEncoderDataset(data_dir / "test.jsonl", tokenizer, max_length)          # 测试集交互型样本

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)   # 训练 loader：打乱
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)      # 验证 loader：不打乱
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)    # 测试 loader：不打乱

    print(f"  train : {len(train_ds):>7,} 条, {len(train_loader):>5} batch")  # 打印训练集条数与 batch 数
    print(f"  val   : {len(val_ds):>7,} 条, {len(val_loader):>5} batch")      # 打印验证集条数与 batch 数
    print(f"  test  : {len(test_ds):>7,} 条, {len(test_loader):>5} batch")    # 打印测试集条数与 batch 数
    return train_loader, val_loader, test_loader    # 返回三个 DataLoader
#endregion
#endregion
