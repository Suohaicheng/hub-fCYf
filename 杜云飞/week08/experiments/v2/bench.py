#!/usr/bin/env python
"""v2 工程实验：推理延迟 / 参数量实测 / 两阶段级联 / FAISS 召回一致性。

对应 plan 里的 F1–F4。四个都用现成的 checkpoint，不重训。

F1 延迟：batch=1 逐条计时（P50/P99），GPU 与 CPU 各一组。
        为什么必须 batch=1：线上「用户问一句→拿一个结果」就是 batch=1，
        用 batch=64 的吞吐去推「毫秒级」会把延迟说小一个数量级。
F2 参数量：sum(p.numel()) 实测 4/8/12 层与 LoRA adapter，核对文档的 45.6M / 110M / 0.22%。
F3 级联：BiEncoder 向量召回 Top-K → CrossEncoder 精排。报 Recall@K / MRR@K / NDCG@K
        与端到端二分类 F1，回答「级联是否优于单阶段」。
F4 FAISS：IndexFlatIP 与 numpy 暴力内积的 Top-K 是否一致；没装 faiss 就退 numpy 并如实标注。

用法：
    python experiments/v2/bench.py --outdir experiments/v2/runs/bench
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 中文字体：Windows 自带雅黑；没有就退黑体，避免图上全是方块
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from transformers import BertTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from model import build_biencoder, build_crossencoder     # noqa: E402

BERT = "D:/AI_learn/Model/bert-base-chinese"


def load_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------- F2 参数量
def f2_params(outdir):
    device = "cpu"
    rows = []
    for layers in (4, 8, 12):
        m = build_biencoder(BERT, pool="mean", num_hidden_layers=layers)
        rows.append({"model": f"BiEncoder {layers}L", "params": sum(p.numel() for p in m.parameters())})
        del m
    ce = build_crossencoder(BERT, num_hidden_layers=4)
    rows.append({"model": "CrossEncoder 4L", "params": sum(p.numel() for p in ce.parameters())})
    del ce

    # LoRA adapter 实测：直接数 safetensors 里的张量（只读 header，不加载权重）
    lora = {"path": "outputs/sft_adapter", "params": None, "base_params": None}
    try:
        from safetensors import safe_open
        with safe_open("outputs/sft_adapter/adapter_model.safetensors", framework="pt") as f:
            lora["params"] = int(sum(f.get_tensor(k).numel() for k in f.keys()))
        lora["n_tensors"] = len(list(f.keys())) if False else None
    except Exception as exc:      # noqa: BLE001
        lora["error"] = repr(exc)
    try:
        from safetensors import safe_open
        from pathlib import Path as _P
        shapes = 0
        for sf in _P("D:/AI_learn/Model/Qwen2-0.5B-Instruct").glob("*.safetensors"):
            with safe_open(str(sf), framework="np") as f:
                for k in f.keys():
                    shapes += int(np.prod(f.get_slice(k).get_shape()))
        lora["base_params"] = shapes
    except Exception as exc:      # noqa: BLE001
        lora["base_error"] = repr(exc)
    if lora.get("params") and lora.get("base_params"):
        lora["ratio_pct"] = round(100 * lora["params"] / lora["base_params"], 4)
    return {"models": rows, "lora": lora}


# ---------------------------------------------------------------- F1 延迟
@torch.no_grad()
def f1_latency(outdir, ckpt_bi, ckpt_ce, n_pairs=100):
    rows = load_rows(ROOT / "data/afqmc/validation.jsonl")[:n_pairs]
    tokenizer = BertTokenizer.from_pretrained(BERT)

    def bench_bi(device, n):
        ck = torch.load(ROOT / ckpt_bi, map_location="cpu", weights_only=False)
        saved = ck.get("args", {}) or {}
        model = build_biencoder(BERT, pool=saved.get("pool", "mean"),
                                num_hidden_layers=saved.get("num_hidden_layers", 4))
        model.load_state_dict(ck["state_dict"]); model.to(device).eval()
        lat = []
        for r in rows[:n]:
            t0 = time.perf_counter()
            for s in (r["sentence1"], r["sentence2"]):
                enc = tokenizer(s, max_length=64, truncation=True, padding="max_length",
                                return_tensors="pt")
                model.encode(enc["input_ids"].to(device), enc["attention_mask"].to(device),
                             enc["token_type_ids"].to(device))
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return lat

    def bench_ce(device, n):
        ck = torch.load(ROOT / ckpt_ce, map_location="cpu", weights_only=False)
        saved = ck.get("args", {}) or {}
        model = build_crossencoder(BERT, num_hidden_layers=saved.get("num_hidden_layers", 4))
        model.load_state_dict(ck["state_dict"]); model.to(device).eval()
        lat = []
        for r in rows[:n]:
            enc = tokenizer(r["sentence1"], r["sentence2"], max_length=128, truncation=True,
                            padding="max_length", return_tensors="pt")
            t0 = time.perf_counter()
            model(enc["input_ids"].to(device), enc["attention_mask"].to(device),
                  enc["token_type_ids"].to(device))
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return lat

    out = {}
    if torch.cuda.is_available():
        out["biencoder_gpu"] = bench_bi(torch.device("cuda"), len(rows))
        out["crossencoder_gpu"] = bench_ce(torch.device("cuda"), len(rows))
        torch.cuda.empty_cache()
    out["biencoder_cpu"] = bench_bi(torch.device("cpu"), min(20, len(rows)))
    stats = {}
    for k, v in out.items():
        v = np.array(v)
        stats[k] = {"n": len(v), "p50_ms": float(np.percentile(v, 50)),
                    "p99_ms": float(np.percentile(v, 99)), "mean_ms": float(v.mean())}
    return {"stats": stats, "raw": out}


# ---------------------------------------------------------------- F3 级联
@torch.no_grad()
def f3_cascade(outdir, ckpt_bi, ckpt_ce, topk_rerank=(10, 20), max_queries=0):
    rows = load_rows(ROOT / "data/afqmc/validation.jsonl")
    if max_queries:
        rows = rows[:max_queries]
    tokenizer = BertTokenizer.from_pretrained(BERT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 文档库 = 所有 sentence2（去重），并记下每个句子的第一条索引
    docs, doc_index = [], {}
    for r in rows:
        s = r["sentence2"]
        if s not in doc_index:
            doc_index[s] = len(docs)
            docs.append(s)

    ck = torch.load(ROOT / ckpt_bi, map_location="cpu", weights_only=False)
    saved = ck.get("args", {}) or {}
    bi = build_biencoder(BERT, pool=saved.get("pool", "mean"),
                         num_hidden_layers=saved.get("num_hidden_layers", 4))
    bi.load_state_dict(ck["state_dict"]); bi.to(device).eval()

    def embed(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            enc = tokenizer(texts[i:i + bs], padding=True, truncation=True,
                            max_length=64, return_tensors="pt")
            out.append(bi.encode(enc["input_ids"].to(device), enc["attention_mask"].to(device),
                                 enc["token_type_ids"].to(device)).cpu())
        return torch.cat(out)

    t0 = time.time()
    doc_emb = embed(docs)
    q_emb = embed([r["sentence1"] for r in rows])
    t_embed = time.time() - t0
    sim = (q_emb @ doc_emb.t()).numpy()                 # (Q, D)
    t_retrieval = time.time() - t0 - t_embed

    labels = np.array([int(r["label"]) for r in rows])
    gold_doc = np.array([doc_index[r["sentence2"]] for r in rows])

    ks = [1, 5, 10, 20, 50]
    order = np.argsort(-sim, axis=1)[:, :max(ks)]
    recall = {}
    for k in ks:
        hit = np.array([gold_doc[i] in set(order[i, :k]) for i in range(len(rows))])
        pos_mask = labels == 1
        recall[k] = float(hit[pos_mask].mean()) if pos_mask.any() else None
    # MRR@10 / NDCG@10（二元相关性，单相关文档）
    rank = np.array([int(np.where(order[i, :10] == gold_doc[i])[0][0]) + 1
                     if gold_doc[i] in order[i, :10] else 0 for i in range(len(rows))])
    pos_mask = labels == 1
    mrr10 = float(np.mean([1.0 / r if r else 0.0 for r in rank[pos_mask]]))
    ndcg10 = float(np.mean([1.0 / np.log2(r + 1) if r else 0.0 for r in rank[pos_mask]]))

    # CrossEncoder 精排 Top-K → 端到端二分类
    ck_ce = torch.load(ROOT / ckpt_ce, map_location="cpu", weights_only=False)
    ce = build_crossencoder(BERT, num_hidden_layers=(ck_ce.get("args", {}) or {}).get("num_hidden_layers", 4))
    ce.load_state_dict(ck_ce["state_dict"]); ce.to(device).eval()

    @torch.no_grad()
    def ce_score(pairs, bs=64):
        out = []
        for i in range(0, len(pairs), bs):
            block = pairs[i:i + bs]
            enc = tokenizer([p[0] for p in block], [p[1] for p in block], padding=True,
                            truncation=True, max_length=128, return_tensors="pt")
            logits = ce(enc["input_ids"].to(device), enc["attention_mask"].to(device),
                        enc["token_type_ids"].to(device))
            out.extend(torch.softmax(logits, -1)[:, 1].cpu().tolist())
        return np.array(out)

    # 单阶段参考：真实配对的 CE 分数（全部样本，一次性算完）
    t0 = time.time()
    s_gold = ce_score([(r["sentence1"], r["sentence2"]) for r in rows])
    t_gold = time.time() - t0
    best_t, best_f1 = 0.0, -1.0
    for t in np.linspace(0, 1, 101):
        v = f1_score(labels, (s_gold >= t).astype(int), average="weighted", zero_division=0)
        if v > best_f1:
            best_f1, best_t = v, t
    single = {"threshold": float(best_t), "f1_w": float(best_f1),
              "acc": float(accuracy_score(labels, (s_gold >= best_t).astype(int)))}

    cascade = {}
    for k in topk_rerank:
        t0 = time.time()
        pairs = [(rows[i]["sentence1"], docs[j]) for i in range(len(rows)) for j in order[i, :k]]
        s = ce_score(pairs).reshape(len(rows), k)
        # 端到端：Top-K 里的最大 CE 分数超过阈值 → 判相似；阈值在 val 上搜（乐观口径，见报告）
        s_max = s.max(axis=1)
        bt, bf1 = 0.0, -1.0
        for t in np.linspace(0, 1, 101):
            v = f1_score(labels, (s_max >= t).astype(int), average="weighted", zero_division=0)
            if v > bf1:
                bf1, bt = v, t
        cascade[k] = {"threshold": float(bt), "f1_w": float(bf1),
                      "acc": float(accuracy_score(labels, (s_max >= bt).astype(int))),
                      "f1_pos": float(f1_score(labels, (s_max >= bt).astype(int),
                                               average="binary", zero_division=0)),
                      "ce_pairs": int(len(pairs)), "rerank_s": round(time.time() - t0, 1),
                      "recall_at_k": recall.get(k)}

    return {"n_queries": len(rows), "n_docs": len(docs),
            "embed_s": round(t_embed, 1), "retrieval_s": round(t_retrieval, 3),
            "recall_at": {str(k): v for k, v in recall.items()},
            "mrr10": mrr10, "ndcg10": ndcg10,
            "single_stage_ce": single, "cascade": {str(k): v for k, v in cascade.items()},
            "ce_gold_s": round(t_gold, 1)}


# ---------------------------------------------------------------- F4 FAISS
def f4_faiss(outdir, ckpt_bi):
    rows = load_rows(ROOT / "data/afqmc/validation.jsonl")
    tokenizer = BertTokenizer.from_pretrained(BERT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ROOT / ckpt_bi, map_location="cpu", weights_only=False)
    saved = ck.get("args", {}) or {}
    bi = build_biencoder(BERT, pool=saved.get("pool", "mean"),
                         num_hidden_layers=saved.get("num_hidden_layers", 4))
    bi.load_state_dict(ck["state_dict"]); bi.to(device).eval()

    @torch.no_grad()
    def embed(texts, bs=128):
        out = []
        for i in range(0, len(texts), bs):
            enc = tokenizer(texts[i:i + bs], padding=True, truncation=True,
                            max_length=64, return_tensors="pt")
            out.append(bi.encode(enc["input_ids"].to(device), enc["attention_mask"].to(device),
                                 enc["token_type_ids"].to(device)).cpu().numpy())
        return np.concatenate(out)

    docs = list(dict.fromkeys([r["sentence2"] for r in rows]))
    mat = embed(docs).astype("float32")
    norms = np.linalg.norm(mat, axis=1)
    queries = embed([r["sentence1"] for r in rows[:100]]).astype("float32")

    result = {"n_docs": len(docs), "n_queries": len(queries),
              "norm_min": float(norms.min()), "norm_max": float(norms.max()),
              "note": "encode() 输出已 L2 归一化，余弦相似度 = 内积，可直接用 IndexFlatIP"}

    t0 = time.time()
    brute = np.argsort(-(queries @ mat.T), axis=1)[:, :5]
    result["numpy_ms"] = round((time.time() - t0) * 1000, 2)

    try:
        import faiss
        index = faiss.IndexFlatIP(mat.shape[1])
        t0 = time.time()
        index.add(mat)
        result["faiss_build_ms"] = round((time.time() - t0) * 1000, 2)
        t0 = time.time()
        D, I = index.search(queries, 5)
        result["faiss_search_ms"] = round((time.time() - t0) * 1000, 2)
        result["faiss_available"] = True
        result["top5_identical"] = bool((I == brute).all())
        result["max_abs_score_diff"] = float(np.abs(D - np.take_along_axis(queries @ mat.T, brute, 1)).max())
    except ImportError:
        result["faiss_available"] = False
        result["top5_identical"] = None
        result["fallback"] = "numpy 暴力内积（faiss 未安装；结论不变，只是没有 IVF/HNSW 的加速）"
    return result


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="v2 工程实验（延迟/参数量/级联/FAISS）")
    ap.add_argument("--outdir", default=str(HERE / "runs" / "bench"))
    ap.add_argument("--ckpt_bi", default="experiments/v1/runs/ablation-epochs-3/ckpt/biencoder_cosine_best.pt")
    ap.add_argument("--ckpt_ce", default="experiments/v1/runs/crossencoder-e1/ckpt/crossencoder_best.pt")
    ap.add_argument("--skip", default="", help="逗号分隔，跳过 f1/f2/f3/f4 之一")
    args = ap.parse_args()
    outdir = Path(args.outdir).resolve()
    (outdir / "fig").mkdir(parents=True, exist_ok=True)
    skip = set(x for x in args.skip.split(",") if x)
    result = {"platform": {"python": sys.version.split()[0], "torch": torch.__version__,
                           "cpu": platform.processor(),
                           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}

    if "f2" not in skip:
        print("[F2] 参数量实测 ...")
        result["f2_params"] = f2_params(outdir)
        for r in result["f2_params"]["models"]:
            print(f"   {r['model']}: {r['params']/1e6:.2f}M")
        print(f"   LoRA: {result['f2_params']['lora']}")

    if "f1" not in skip:
        print("[F1] 延迟 benchmark（batch=1）...")
        result["f1_latency"] = f1_latency(outdir, args.ckpt_bi, args.ckpt_ce)
        for k, v in result["f1_latency"]["stats"].items():
            print(f"   {k}: P50={v['p50_ms']:.2f}ms P99={v['p99_ms']:.2f}ms (n={v['n']})")

    if "f3" not in skip:
        print("[F3] 两阶段级联 ...")
        result["f3_cascade"] = f3_cascade(outdir, args.ckpt_bi, args.ckpt_ce)
        print(f"   Recall@10={result['f3_cascade']['recall_at']['10']:.4f} "
              f"MRR@10={result['f3_cascade']['mrr10']:.4f} "
              f"NDCG@10={result['f3_cascade']['ndcg10']:.4f}")
        print(f"   单阶段CE F1w={result['f3_cascade']['single_stage_ce']['f1_w']:.4f}  "
              f"级联K=20 F1w={result['f3_cascade']['cascade']['20']['f1_w']:.4f}")

    if "f4" not in skip:
        print("[F4] FAISS 召回一致性 ...")
        result["f4_faiss"] = f4_faiss(outdir, args.ckpt_bi)
        print(f"   {result['f4_faiss']}")

    (outdir / "bench.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # 图：级联 recall 曲线 + 延迟柱状
    if "f3" in result:
        ks = [int(k) for k in result["f3_cascade"]["recall_at"]]
        vs = [result["f3_cascade"]["recall_at"][str(k)] for k in ks]
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        ax.plot(ks, vs, "o-")
        for k, v in zip(ks, vs):
            ax.annotate(f"{v:.3f}", (k, v), textcoords="offset points", xytext=(0, 6), fontsize=7)
        ax.set_xlabel("K（召回候选数）"); ax.set_ylabel("Recall@K（正例）")
        ax.set_title("两阶段级联：BiEncoder 召回率"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(outdir / "fig" / "v2_cascade_recall.png", dpi=150); plt.close(fig)

    if "f1" in result:
        st = result["f1_latency"]["stats"]
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        ax.bar(range(len(st)), [v["p50_ms"] for v in st.values()], color="#4c72b0")
        ax.errorbar(range(len(st)), [v["p50_ms"] for v in st.values()],
                    yerr=[[v["p50_ms"] - v["p50_ms"] for v in st.values()],
                          [v["p99_ms"] - v["p50_ms"] for v in st.values()]],
                    fmt="none", ecolor="black", capsize=4)
        ax.set_xticks(range(len(st)), list(st.keys()), rotation=15, fontsize=8)
        ax.set_ylabel("延迟 ms（柱=P50，须=P99，batch=1）")
        ax.set_title("推理延迟实测"); fig.tight_layout()
        fig.savefig(outdir / "fig" / "v2_latency.png", dpi=150); plt.close(fig)

    print(f"\n→ {outdir / 'bench.json'}")


if __name__ == "__main__":
    main()
