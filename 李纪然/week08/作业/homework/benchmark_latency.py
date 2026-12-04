"""
O(1) vs O(N)：把课程里的架构结论在自己机器上量一遍

测三件事（都在同一个 checkpoint 的真实权重上）：
  1. BiEncoder 编码吞吐：多少句/秒 → 1 万、100 万文档离线建索引要多久
  2. BiEncoder 单 query 检索延迟：query 编码 + 与 N 个文档向量做内积 Top-K
  3. CrossEncoder 打分吞吐：多少对/秒 → 精排 100 条 / 全量 1 万条各要多久

用法：python benchmark_latency.py [--n_docs 2000] [--n_queries 100]
产物：outputs/results/latency.json（报告直接引用）
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.data import load_pairs
from common.log import get_device
from common.model import BiEncoder, CrossEncoder
from common.paths import CKPT_DIR, RESULT_DIR, resolve_model
from transformers import BertTokenizer


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bi_ckpt", default=str(CKPT_DIR / "bi_bert_cosine_best.pt"))
    ap.add_argument("--cross_ckpt", default=str(CKPT_DIR / "cross_bert_best.pt"))
    ap.add_argument("--n_docs", default=2000, type=int)
    ap.add_argument("--n_queries", default=100, type=int)
    ap.add_argument("--batch_size", default=64, type=int)
    return ap.parse_args()


def load(ckpt_path, cls, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model_dir = cfg.get("model_dir") or str(resolve_model(cfg["base_model_alias"]))
    kwargs = {"num_hidden_layers": cfg["layers"]}
    if cls is BiEncoder:
        kwargs["pool"] = cfg.get("pool", "mean")
    model = cls(model_dir, **kwargs)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, BertTokenizer.from_pretrained(model_dir), cfg


@torch.no_grad()
def encode_texts(model, tokenizer, texts, max_length, device, batch_size):
    vecs = []
    t0 = time.time()
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], max_length=max_length, truncation=True,
                        padding=True, return_tensors="pt")
        tt = enc.get("token_type_ids", torch.zeros_like(enc["input_ids"]))
        vecs.append(model.encode(enc["input_ids"].to(device),
                                 enc["attention_mask"].to(device),
                                 tt.to(device)).cpu())
    torch.mps.synchronize() if device.type == "mps" else None
    return torch.cat(vecs), time.time() - t0


@torch.no_grad()
def score_pairs(model, tokenizer, pairs, max_length, device, batch_size):
    t0 = time.time()
    n = 0
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        enc = tokenizer([a for a, _ in chunk], [b for _, b in chunk], max_length=max_length,
                        truncation=True, padding=True, return_tensors="pt")
        tt = enc.get("token_type_ids", torch.zeros_like(enc["input_ids"]))
        model(enc["input_ids"].to(device), enc["attention_mask"].to(device), tt.to(device))
        n += len(chunk)
    if device.type == "mps":
        torch.mps.synchronize()
    return n, time.time() - t0


def main():
    args = parse_args()
    device = get_device("auto")
    rows = load_pairs("lcqmc", "test")
    docs = list({r["sentence2"] for r in rows})[:args.n_docs]
    queries = [r["sentence1"] for r in rows[:args.n_queries]]

    out = {"device": str(device), "n_docs": len(docs), "n_queries": len(queries)}

    # ── BiEncoder：离线编码 + 在线检索 ──────────────────────────────────
    bi, tok, cfg = load(args.bi_ckpt, BiEncoder, device)
    # warmup
    encode_texts(bi, tok, docs[:8], cfg["max_length"], device, 8)
    doc_vecs, t_docs = encode_texts(bi, tok, docs, cfg["max_length"], device, args.batch_size)
    out["bi_docs_per_s"] = round(len(docs) / t_docs, 1)
    out["bi_ms_per_doc"] = round(t_docs / len(docs) * 1000, 2)

    # query 编码 + 与全部文档向量内积 Top-10
    t0 = time.time()
    for q in queries:
        qv, _ = encode_texts(bi, tok, [q], cfg["max_length"], device, 1)
        torch.topk(doc_vecs @ qv[0], k=10)
    if device.type == "mps":
        torch.mps.synchronize()
    out["bi_query_latency_ms"] = round((time.time() - t0) / len(queries) * 1000, 2)
    out["bi_index_10k_s"] = round(10000 / out["bi_docs_per_s"], 1)
    out["bi_index_1m_h"] = round(1_000_000 / out["bi_docs_per_s"] / 3600, 2)

    # ── CrossEncoder：每对一次前向 ─────────────────────────────────────
    cross, ctok, ccfg = load(args.cross_ckpt, CrossEncoder, device)
    pairs = [(r["sentence1"], r["sentence2"]) for r in rows[:200]]
    score_pairs(cross, ctok, pairs[:8], ccfg["max_length"], device, 8)     # warmup
    n, t_pairs = score_pairs(cross, ctok, pairs, ccfg["max_length"], device, args.batch_size)
    out["cross_pairs_per_s"] = round(n / t_pairs, 1)
    out["cross_ms_per_pair"] = round(t_pairs / n * 1000, 2)
    out["cross_100_pairs_s"] = round(100 / out["cross_pairs_per_s"], 2)
    out["cross_10k_pairs_s"] = round(10000 / out["cross_pairs_per_s"], 1)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "latency.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
