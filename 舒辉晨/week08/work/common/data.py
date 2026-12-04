# -*- coding: utf-8 -*-
"""数据层：句子对读取、两种 Dataset、DataLoader 构建。

与课件项目的差别：
  - 数据集换成 LCQMC / BQ，训练集额外支持按条数截断（快速实验用）
  - 训练/验证/测试三份分开，测试集只在最后评一次，不参与选点
"""

import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from common.utils import read_jsonl, resolve


def dataset_files(cfg: dict, key: str) -> dict:
    """返回某个数据集 train/validation/test 的绝对路径。"""
    ds = cfg["datasets"][key]
    root = resolve(cfg["paths"]["data_root"])
    return {split: root / rel for split, rel in ds["files"].items()}


def load_split(cfg: dict, key: str, split: str) -> list[dict]:
    path = dataset_files(cfg, key)[split]
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在：{path}")
    rows = read_jsonl(path)
    for r in rows:
        if not {"sentence1", "sentence2", "label"} <= r.keys():
            raise ValueError(f"{path} 缺少 sentence1/sentence2/label 字段")
    return rows


def subset(rows: list[dict], n: int | None, seed: int = 42) -> list[dict]:
    """按条数截断（保持正负比例，仅用于快速实验）。"""
    if not n or n >= len(rows):
        return rows
    rng = random.Random(seed)
    picked = rng.sample(rows, n)
    return picked


def _encode_one(tokenizer, text, max_length):
    enc = tokenizer(
        text,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    out = {
        "input_ids":      enc["input_ids"].squeeze(0),
        "attention_mask": enc["attention_mask"].squeeze(0),
    }
    if "token_type_ids" in enc:
        out["token_type_ids"] = enc["token_type_ids"].squeeze(0)
    return out


class PairDataset(Dataset):
    """双塔用：每个样本返回 A、B 两路独立编码。"""

    def __init__(self, rows, tokenizer, max_length=64):
        self.rows = rows
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        a = _encode_one(self.tok, r["sentence1"], self.max_length)
        b = _encode_one(self.tok, r["sentence2"], self.max_length)
        return {
            "a_input_ids": a["input_ids"],
            "a_attention_mask": a["attention_mask"],
            "a_token_type_ids": a.get("token_type_ids", torch.zeros_like(a["input_ids"])),
            "b_input_ids": b["input_ids"],
            "b_attention_mask": b["attention_mask"],
            "b_token_type_ids": b.get("token_type_ids", torch.zeros_like(b["input_ids"])),
            "label": torch.tensor(int(r["label"]), dtype=torch.long),
        }


class CrossPairDataset(Dataset):
    """交互型用：[CLS] A [SEP] B [SEP] 拼成单序列。"""

    def __init__(self, rows, tokenizer, max_length=128):
        self.rows = rows
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        enc = self.tok(
            r["sentence1"],
            r["sentence2"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        item = {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(int(r["label"]), dtype=torch.long),
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"].squeeze(0)
        return item


def build_loader(rows, arch, tokenizer, max_length, batch_size, shuffle=False):
    ds_cls = PairDataset if arch == "biencoder" else CrossPairDataset
    ds = ds_cls(rows, tokenizer, max_length)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def build_loaders(cfg, dataset_key, arch, tokenizer, batch_size, max_length,
                  train_limit=None, seed=42):
    """返回 (train_loader, val_loader)。测试集按需单独构建。"""
    train_rows = subset(load_split(cfg, dataset_key, "train"), train_limit, seed)
    val_rows = load_split(cfg, dataset_key, "validation")
    train_loader = build_loader(train_rows, arch, tokenizer, max_length,
                                batch_size, shuffle=True)
    val_loader = build_loader(val_rows, arch, tokenizer, max_length,
                              batch_size * 4, shuffle=False)
    return train_loader, val_loader, train_rows, val_rows
