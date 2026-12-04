"""
数据加载：换数据集只需要换一张注册表

作业的第一件事是「更换数据集」：课程主线用 AFQMC（金融），这里换成
LCQMC（通用开放域问句）做训练与主评测，再用 BQ（银行客服）与 AFQMC（金融）
做**域外**评测，观察模型与阈值能不能跨域。

统一字段：{"sentence1", "sentence2", "label"}，label=1 相似 / 0 不相似。

两个工程细节（比课程快照更适合多次实验）：
  1. **提前 tokenize**：DataLoader 里逐条 tokenize 是 CPU 单线程瓶颈，会把 MPS
     喂不满；这里把整个 split 一次性批量 tokenize 成 list[Tensor]，训练时零开销。
  2. **动态 padding**：batch 内按最长样本 padding，而不是全量 padding 到
     max_length=64/128。LCQMC 句对长度 p95 只有 37，动态 padding 省掉约 1/3 计算。
"""

import json
import random
from pathlib import Path

import torch
import transformers
from torch.utils.data import DataLoader, Dataset

from common.paths import DATA_DIR

# 句对 longest_first 截断会逐句打一条 warning（BQ 长句会刷屏），这里调低日志级别
transformers.logging.set_verbosity_error()

# ── 数据集注册表 ──────────────────────────────────────────────────────────
# split → 文件；训练域是 lcqmc，bq/afqmc 只有 val（域外评测用）。
DATASETS = {
    "lcqmc": {
        "label": "LCQMC · 通用开放域问句",
        "domain": "通用问答",
        "split": {
            "train": "lcqmc_train.jsonl",
            "validation": "lcqmc_validation.jsonl",
            "test": "lcqmc_test.jsonl",
        },
        "role": "训练域 + 主评测",
    },
    "bq": {
        "label": "BQ Corpus · 银行客服问句",
        "domain": "银行客服",
        "split": {"validation": "bq_validation.jsonl"},
        "role": "域外（只评测）",
    },
    "afqmc": {
        "label": "AFQMC · 蚂蚁金融问句",
        "domain": "金融",
        "split": {"validation": "afqmc_validation.jsonl"},
        "role": "域外（只评测）",
    },
}


# ── 读数据 ────────────────────────────────────────────────────────────────

def load_pairs(dataset: str, split: str) -> list[dict]:
    """读一个 split，返回 [{"sentence1","sentence2","label"}]"""
    if dataset not in DATASETS:
        raise KeyError(f"未知数据集 {dataset}，可选：{list(DATASETS)}")
    if split not in DATASETS[dataset]["split"]:
        raise KeyError(f"{dataset} 没有 {split}，可选：{list(DATASETS[dataset]['split'])}")
    path = DATA_DIR / DATASETS[dataset]["split"][split]

    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["label"] < 0:      # CLUE 无标签 test，跳过
                continue
            rows.append({
                "sentence1": str(r["sentence1"]),
                "sentence2": str(r["sentence2"]),
                "label": int(r["label"]),
            })
    return rows


def subset(rows: list[dict], limit: int | None, seed: int = 42) -> list[dict]:
    """冒烟测试用：按固定 seed 抽样 limit 条"""
    if not limit or limit >= len(rows):
        return rows
    rng = random.Random(seed)
    return rng.sample(rows, limit)


def dataset_stats(rows: list[dict]) -> dict:
    n = len(rows)
    pos = sum(r["label"] for r in rows)
    lens = sorted(len(r["sentence1"]) + len(r["sentence2"]) for r in rows)
    q = lambda p: lens[min(len(lens) - 1, int(len(lens) * p))]
    return {
        "n": n,
        "pos": pos,
        "pos_ratio": round(pos / n, 4) if n else 0.0,
        "len_p50": q(0.50),
        "len_p95": q(0.95),
        "len_max": lens[-1] if lens else 0,
    }


# ── 批量 tokenize（一次性，训练时零开销）──────────────────────────────────

def _tokenize_texts(tokenizer, texts: list[str], max_length: int, batch: int = 4096):
    """返回 list[Tensor]（变长，不 padding；padding 交给 collate 动态做）"""
    out_ids, out_mask, out_tt = [], [], []
    for i in range(0, len(texts), batch):
        enc = tokenizer(
            texts[i:i + batch],
            max_length=max_length,
            truncation=True,
            padding=False,
            return_tensors=None,     # 返回 python list，便于变长保存
        )
        out_ids.extend(enc["input_ids"])
        out_mask.extend(enc["attention_mask"])
        if "token_type_ids" in enc and enc["token_type_ids"] is not None:
            out_tt.extend(enc["token_type_ids"])
        else:                        # RoBERTa 类 tokenizer 不返回 token_type_ids
            out_tt.extend([[0] * len(x) for x in enc["input_ids"]])
    return ([torch.tensor(x, dtype=torch.long) for x in out_ids],
            [torch.tensor(x, dtype=torch.long) for x in out_mask],
            [torch.tensor(x, dtype=torch.long) for x in out_tt])


def _tokenize_pairs(tokenizer, rows, max_length):
    """句对两条分别 tokenize（BiEncoder 用）"""
    ids_a, mask_a, tt_a = _tokenize_texts(tokenizer, [r["sentence1"] for r in rows], max_length)
    ids_b, mask_b, tt_b = _tokenize_texts(tokenizer, [r["sentence2"] for r in rows], max_length)
    return ids_a, mask_a, tt_a, ids_b, mask_b, tt_b


# ── Dataset ──────────────────────────────────────────────────────────────

class PairDataset(Dataset):
    """BiEncoder 用：返回两句各自的 ids/mask/token_type + label"""

    def __init__(self, tokenizer, rows, max_length: int):
        self.rows = rows
        (self.ids_a, self.mask_a, self.tt_a,
         self.ids_b, self.mask_b, self.tt_b) = _tokenize_pairs(tokenizer, rows, max_length)
        self.labels = torch.tensor([r["label"] for r in rows], dtype=torch.long)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return {
            "input_ids_a": self.ids_a[i], "attention_mask_a": self.mask_a[i], "token_type_ids_a": self.tt_a[i],
            "input_ids_b": self.ids_b[i], "attention_mask_b": self.mask_b[i], "token_type_ids_b": self.tt_b[i],
            "label": self.labels[i],
        }


class TripletDataset(Dataset):
    """
    TripletLoss 用：(anchor, positive, negative)

    构建：从每条正例 (a, p) 出发，优先取「与 anchor 配过对的负例」，
    没有就从全局句池随机抽。这是课程里的离线随机负采样；
    进阶是在线难负例（同 batch 内相似度最高的非正例），本次作业不做。
    """

    def __init__(self, tokenizer, rows, max_length: int, seed: int = 42):
        rng = random.Random(seed)
        neg_by_sent, all_sents = {}, set()
        for r in rows:
            a, b = r["sentence1"], r["sentence2"]
            all_sents.add(a); all_sents.add(b)
            if r["label"] == 0:
                neg_by_sent.setdefault(a, []).append(b)
                neg_by_sent.setdefault(b, []).append(a)
        pool = sorted(all_sents)

        self.triplets = []
        for r in rows:
            if r["label"] != 1:
                continue
            a, p = r["sentence1"], r["sentence2"]
            negs = neg_by_sent.get(a)
            if negs:
                n = rng.choice(negs)
            else:
                n = a
                while n == a or n == p:
                    n = rng.choice(pool)
            self.triplets.append((a, p, n))

        texts = [x for t in self.triplets for x in t]
        ids, mask, tt = _tokenize_texts(tokenizer, texts, max_length)
        self.ids = [ids[i:i + 3] for i in range(0, len(ids), 3)]     # [[a,p,n], ...]
        self.mask = [mask[i:i + 3] for i in range(0, len(mask), 3)]
        self.tt = [tt[i:i + 3] for i in range(0, len(tt), 3)]
        print(f"  [triplet] 由 {sum(r['label'] for r in rows):,} 条正例构建 "
              f"{len(self.triplets):,} 个三元组")

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, i):
        return {
            "input_ids_a": self.ids[i][0], "attention_mask_a": self.mask[i][0], "token_type_ids_a": self.tt[i][0],
            "input_ids_p": self.ids[i][1], "attention_mask_p": self.mask[i][1], "token_type_ids_p": self.tt[i][1],
            "input_ids_n": self.ids[i][2], "attention_mask_n": self.mask[i][2], "token_type_ids_n": self.tt[i][2],
        }


class CrossPairDataset(Dataset):
    """CrossEncoder 用：句对拼成一个序列（[CLS] A [SEP] B [SEP]）"""

    def __init__(self, tokenizer, rows, max_length: int):
        self.rows = rows
        enc = tokenizer(
            [r["sentence1"] for r in rows],
            [r["sentence2"] for r in rows],
            max_length=max_length, truncation=True, padding=False, return_tensors=None,
        )
        self.ids = [torch.tensor(x, dtype=torch.long) for x in enc["input_ids"]]
        self.mask = [torch.tensor(x, dtype=torch.long) for x in enc["attention_mask"]]
        if "token_type_ids" in enc and enc["token_type_ids"] is not None:
            self.tt = [torch.tensor(x, dtype=torch.long) for x in enc["token_type_ids"]]
        else:
            self.tt = [torch.zeros_like(x) for x in self.ids]
        self.labels = torch.tensor([r["label"] for r in rows], dtype=torch.long)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return {
            "input_ids": self.ids[i],
            "attention_mask": self.mask[i],
            "token_type_ids": self.tt[i],
            "label": self.labels[i],
        }


# ── 动态 padding 的 collate ──────────────────────────────────────────────

def _pad(key: str, batch: list[dict], pad_id: int = 0):
    seqs = [b[key] for b in batch]
    return torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=pad_id)


def collate_pair(batch):
    return {
        "input_ids_a": _pad("input_ids_a", batch),
        "attention_mask_a": _pad("attention_mask_a", batch),
        "token_type_ids_a": _pad("token_type_ids_a", batch),
        "input_ids_b": _pad("input_ids_b", batch),
        "attention_mask_b": _pad("attention_mask_b", batch),
        "token_type_ids_b": _pad("token_type_ids_b", batch),
        "label": torch.stack([b["label"] for b in batch]),
    }


def collate_triplet(batch):
    out = {}
    for side in ("a", "p", "n"):
        for k in ("input_ids", "attention_mask", "token_type_ids"):
            out[f"{k}_{side}"] = _pad(f"{k}_{side}", batch)
    return out


def collate_cross(batch):
    return {
        "input_ids": _pad("input_ids", batch),
        "attention_mask": _pad("attention_mask", batch),
        "token_type_ids": _pad("token_type_ids", batch),
        "label": torch.stack([b["label"] for b in batch]),
    }


# ── DataLoader 工厂 ──────────────────────────────────────────────────────

def make_loader(ds, batch_size, shuffle=False, collate=None, seed=42):
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        collate_fn=collate or collate_pair,
        generator=gen if shuffle else None,
        drop_last=False,
    )


def build_biencoder_loaders(tokenizer, max_length, batch_size, train_limit=None,
                            seed=42, need_test=True, dataset="lcqmc"):
    """训练域 LCQMC 的 train/val/test（cosine 与评估共用 PairDataset）"""
    train_rows = subset(load_pairs(dataset, "train"), train_limit, seed)
    val_rows = load_pairs(dataset, "validation")
    test_rows = load_pairs(dataset, "test") if need_test else []

    print(f"  {dataset} train: {len(train_rows):,} | val: {len(val_rows):,} | test: {len(test_rows):,}")
    train_ds = PairDataset(tokenizer, train_rows, max_length)
    val_ds = PairDataset(tokenizer, val_rows, max_length)
    test_ds = PairDataset(tokenizer, test_rows, max_length) if need_test else None

    return {
        "train": make_loader(train_ds, batch_size, True, collate_pair, seed),
        "val": make_loader(val_ds, batch_size, False, collate_pair),
        "test": make_loader(test_ds, batch_size, False, collate_pair) if test_ds else None,
    }


def build_triplet_loaders(tokenizer, max_length, batch_size, train_limit=None, seed=42):
    train_rows = subset(load_pairs("lcqmc", "train"), train_limit, seed)
    val_rows = load_pairs("lcqmc", "validation")
    train_ds = TripletDataset(tokenizer, train_rows, max_length, seed=seed)
    val_ds = PairDataset(tokenizer, val_rows, max_length)
    return {
        "train": make_loader(train_ds, batch_size, True, collate_triplet, seed),
        "val": make_loader(val_ds, batch_size, False, collate_pair),
        "test": None,
    }


def build_crossencoder_loaders(tokenizer, max_length, batch_size, train_limit=None,
                               seed=42, need_test=True, dataset="lcqmc"):
    train_rows = subset(load_pairs(dataset, "train"), train_limit, seed)
    val_rows = load_pairs(dataset, "validation")
    test_rows = load_pairs(dataset, "test") if need_test else []

    print(f"  {dataset} train: {len(train_rows):,} | val: {len(val_rows):,} | test: {len(test_rows):,}")
    train_ds = CrossPairDataset(tokenizer, train_rows, max_length)
    val_ds = CrossPairDataset(tokenizer, val_rows, max_length)
    test_ds = CrossPairDataset(tokenizer, test_rows, max_length) if need_test else None

    return {
        "train": make_loader(train_ds, batch_size, True, collate_cross, seed),
        "val": make_loader(val_ds, batch_size, False, collate_cross),
        "test": make_loader(test_ds, batch_size, False, collate_cross) if test_ds else None,
    }


def build_eval_loader(tokenizer, dataset, split, max_length, batch_size, mode="pair"):
    """评估任意数据集：mode=pair（Bi）或 cross（Cross）"""
    rows = load_pairs(dataset, split)
    if mode == "pair":
        ds = PairDataset(tokenizer, rows, max_length)
        return make_loader(ds, batch_size, False, collate_pair), rows
    ds = CrossPairDataset(tokenizer, rows, max_length)
    return make_loader(ds, batch_size, False, collate_cross), rows
