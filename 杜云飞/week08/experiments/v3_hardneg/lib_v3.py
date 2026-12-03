#!/usr/bin/env python
"""v3 共享库：打分、指标、错例导出、三元组数据集。

为什么单独一个库：训练脚本、评估脚本、分析脚本必须用**同一套**阈值搜索与指标定义，
否则"第 2 轮变差"可能只是三处代码对阈值处理不同造成的。口径集中在这里，只改一处。
"""

from __future__ import annotations

import csv
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)
from torch.utils.data import Dataset
from transformers import BertTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import build_biencoder     # noqa: E402

BERT = "D:/AI_learn/Model/bert-base-chinese"


# ---------------------------------------------------------------- 数据
def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


class TripletRows(Dataset):
    """(anchor, positive, negative) 三元组数据集；行内直接是字符串。"""

    def __init__(self, rows, tokenizer, max_length=64):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def _enc(self, text):
        e = self.tokenizer(text, max_length=self.max_length, truncation=True,
                           padding="max_length", return_tensors="pt")
        return {k: e[k].squeeze(0) for k in ("input_ids", "attention_mask", "token_type_ids")}

    def __getitem__(self, i):
        r = self.rows[i]
        a = self._enc(r["anchor"])
        p = self._enc(r["positive"])
        n = self._enc(r["negative"])
        return {
            "input_ids_a": a["input_ids"], "attention_mask_a": a["attention_mask"],
            "token_type_ids_a": a["token_type_ids"],
            "input_ids_p": p["input_ids"], "attention_mask_p": p["attention_mask"],
            "token_type_ids_p": p["token_type_ids"],
            "input_ids_n": n["input_ids"], "attention_mask_n": n["attention_mask"],
            "token_type_ids_n": n["token_type_ids"],
        }


class PairRows(Dataset):
    """(sentence1, sentence2, label) 句对数据集，评估用（与训练口径无关，只要顺序稳定）。"""

    def __init__(self, rows, tokenizer, max_length=64):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def _enc(self, text):
        e = self.tokenizer(text, max_length=self.max_length, truncation=True,
                           padding="max_length", return_tensors="pt")
        return {k: e[k].squeeze(0) for k in ("input_ids", "attention_mask", "token_type_ids")}

    def __getitem__(self, i):
        r = self.rows[i]
        a = self._enc(r["sentence1"])
        b = self._enc(r["sentence2"])
        return {
            "input_ids_a": a["input_ids"], "attention_mask_a": a["attention_mask"],
            "token_type_ids_a": a["token_type_ids"],
            "input_ids_b": b["input_ids"], "attention_mask_b": b["attention_mask"],
            "token_type_ids_b": b["token_type_ids"],
            "label": torch.tensor(int(r["label"]), dtype=torch.long),
        }


# ---------------------------------------------------------------- 模型与打分
def load_biencoder(ckpt_path=None, bert_path=BERT, pool="mean", layers=4, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_biencoder(bert_path, pool=pool, num_hidden_layers=layers)
    if ckpt_path:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved = ck.get("args", {}) or {}
        if saved:
            model = build_biencoder(bert_path, pool=saved.get("pool", pool),
                                    num_hidden_layers=saved.get("num_hidden_layers", layers))
        model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), device


@torch.no_grad()
def score_pairs(model, rows, tokenizer, device, max_length=64, batch_size=64):
    """逐对余弦相似度；返回 (sims, labels)，顺序与 rows 一致。"""
    sims = []
    for i in range(0, len(rows), batch_size):
        block = rows[i:i + batch_size]
        ea = tokenizer([r["sentence1"] for r in block], padding=True, truncation=True,
                       max_length=max_length, return_tensors="pt").to(device)
        eb = tokenizer([r["sentence2"] for r in block], padding=True, truncation=True,
                       max_length=max_length, return_tensors="pt").to(device)
        va = model.encode(**ea)
        vb = model.encode(**eb)
        sims.extend(F.cosine_similarity(va, vb).cpu().tolist())
    labels = np.array([int(r["label"]) for r in rows])
    return np.array(sims), labels


def find_threshold(labels, sims, grid=201):
    """与 v1 evaluate.py 同口径：weighted-F1 最优（并列取更小阈值）。"""
    best_t, best_v = 0.5, -1.0
    for t in np.linspace(0.0, 1.0, grid):
        pred = (sims >= t).astype(int)
        v = f1_score(labels, pred, average="weighted", zero_division=0)
        if v > best_v + 1e-12:
            best_v, best_t = v, t
    return float(best_t), float(best_v)


def metrics_at(labels, sims, thr):
    pred = (sims >= thr).astype(int)
    pos, neg = sims[labels == 1], sims[labels == 0]
    mu_p = float(pos.mean()) if len(pos) else float("nan")
    mu_n = float(neg.mean()) if len(neg) else float("nan")
    sd_p = float(pos.std()) if len(pos) else float("nan")
    sd_n = float(neg.std()) if len(neg) else float("nan")
    dprime = float((mu_p - mu_n) / np.sqrt((sd_p ** 2 + sd_n ** 2) / 2 + 1e-12))
    return {
        "threshold": float(thr),
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "f1_weighted": float(f1_score(labels, pred, average="weighted", zero_division=0)),
        "f1_pos": float(f1_score(labels, pred, average="binary", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(labels, pred)),
        "auc": float(roc_auc_score(labels, sims)),
        "mu_pos": mu_p, "mu_neg": mu_n, "sd_pos": sd_p, "sd_neg": sd_n,
        "margin": mu_p - mu_n,
        "dprime": dprime,
        "n_fp": int(((pred == 1) & (labels == 0)).sum()),
        "n_fn": int(((pred == 0) & (labels == 1)).sum()),
        "n_tp": int(((pred == 1) & (labels == 1)).sum()),
        "n_tn": int(((pred == 0) & (labels == 0)).sum()),
        "majority_base": float(max(labels.mean(), 1 - labels.mean())),
    }


# ---------------------------------------------------------------- 错例导出
def jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def export_errors(rows, sims, thr, outdir, tag):
    """导出 FP/FN 到 CSV，并给最难的 50 条 FP 生成人工复核用的 markdown。"""
    outdir = Path(outdir)
    (outdir / "errors").mkdir(parents=True, exist_ok=True)
    recs = []
    for i, r in enumerate(rows):
        y = int(r["label"])
        sim = float(sims[i])
        pred = int(sim >= thr)
        if pred == y:
            continue
        recs.append({
            "idx": i, "err": "FP" if y == 0 else "FN",
            "label": y, "pred": pred, "sim": round(sim, 6),
            "jaccard": round(jaccard(r["sentence1"], r["sentence2"]), 4),
            "sentence1": r["sentence1"], "sentence2": r["sentence2"],
        })
    path = outdir / "errors" / f"{tag}_errors.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()) if recs else
                           ["idx", "err", "label", "pred", "sim", "jaccard", "sentence1", "sentence2"])
        w.writeheader()
        w.writerows(recs)
    fps = [r for r in recs if r["err"] == "FP"]
    fns = [r for r in recs if r["err"] == "FN"]
    if fps:
        fps_sorted = sorted(fps, key=lambda r: -r["sim"])[:50]
        lines = ["# " + tag + " 最难的 50 条 FP（真负例被判相似）", "",
                 "> 用途：人工判断这些是不是标注噪声。jaccard 高 + 语义几乎一致 => 疑似噪声。", "",
                 "| # | score | jaccard | 句子A | 句子B | 疑似噪声 |", "|---:|---:|---:|---|---|---|"]
        for k, r in enumerate(fps_sorted, 1):
            lines.append(f"| {k} | {r['sim']:.3f} | {r['jaccard']:.2f} | "
                         f"{r['sentence1'][:40]} | {r['sentence2'][:40]} | |")
        (outdir / "errors" / f"{tag}_top50_fp.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"n_fp": len(fps), "n_fn": len(fns), "csv": str(path),
            "fp_jaccard_median": float(np.median([r["jaccard"] for r in fps])) if fps else None,
            "fn_jaccard_median": float(np.median([r["jaccard"] for r in fns])) if fns else None}


def anisotropy(model, tokenizer, device, sentences, max_length=64):
    """各向异性：随机句对之间的平均余弦（越高越"挤在一个锥体里"）+ 有效秩。"""
    import torch as T
    embs = []
    with T.no_grad():
        for i in range(0, len(sentences), 64):
            e = tokenizer(sentences[i:i + 64], padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(device)
            embs.append(model.encode(**e).cpu())
    M = T.cat(embs)
    n = M.size(0)
    if n > 1:
        sim = M @ M.t()
        off = sim[~T.eye(n, dtype=bool)]
        mean_pair = float(off.mean())
    else:
        mean_pair = float("nan")
    s = T.linalg.svd(M, full_matrices=False).S
    p = (s ** 2) / (s ** 2).sum()
    eff_rank = float(T.exp(-(p * T.log(p + 1e-12)).sum()))
    return mean_pair, eff_rank
