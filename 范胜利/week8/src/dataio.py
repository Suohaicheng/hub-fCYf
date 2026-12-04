"""数据加载 / 采样 / 向量化（AFQMC 句对匹配）"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch

# 数据目录：优先用项目内自带的 data/afqmc（交付目录自包含），
# 找不到再回退到课程原始路径。
_LOCAL = Path(__file__).resolve().parents[1] / "data" / "afqmc"
_COURSE = Path("/Users/fvictory/Desktop/八斗学院/八斗精品班/第八周 匹配任务/week8-文本匹配/code/data/afqmc")
DATA_DIR = _LOCAL if (_LOCAL / "train.jsonl").exists() else _COURSE


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stratified_subset(rows: list[dict], n: int, seed: int = 42) -> list[dict]:
    """按标签比例抽样，保证子集里正负比例与全集一致（可复现）"""
    if n >= len(rows):
        return list(rows)
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_pos = round(n * len(pos) / len(rows))
    n_neg = n - n_pos
    out = pos[:n_pos] + neg[:n_neg]
    rng.shuffle(out)
    return out


def tokenize_sentences(tok, texts, max_len: int) -> dict:
    enc = tok(texts, truncation=True, max_length=max_len, padding=False)
    return enc


def pad_batch(tok, batch_texts, max_len: int) -> dict:
    enc = tok(batch_texts, truncation=True, max_length=max_len, padding="max_length",
              return_tensors="pt")
    return dict(enc)


def encode_pairs(tok, s1: list[str], s2: list[str], max_len: int):
    """跨句编码：[CLS] s1 [SEP] s2 [SEP]，token_type_ids 区分两段"""
    enc = tok(s1, s2, truncation="longest_first", max_length=max_len,
              padding="max_length", return_tensors="pt")
    return dict(enc)


def batch_iter(n: int, bs: int, shuffle: bool, rng: random.Random | None = None):
    idx = list(range(n))
    if shuffle:
        (rng or random).shuffle(idx)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def to_tensor_batch(enc: dict, idx: list[int]) -> dict:
    return {k: v[idx] for k, v in enc.items()}


def move(batch: dict, device: str, model_type: str) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            if k == "token_type_ids" and model_type not in ("bert",):
                continue  # RoBERTa 等不接受 token_type_ids
            out[k] = v.to(device)
    return out
