#!/usr/bin/env python
"""真实推理的文本匹配搜索服务（FastAPI）。

不是 mock：模型真加载、索引真建、每路真跑、分数真算。
- 多路召回：bm25 / tfidf / bi4 / bi12 / qwen3（任意组合）
- 融合：rrf（rank fusion）/ weighted（归一化加权）/ cascade（单路召回 + 精排）
- 精排：CrossEncoder（4 层，3ep）
- 决策：双阈值（high / low）+ 兜底（低分 / 分差小 / 词面不重叠）
- /stats 给出各分位延迟；/admin 可改配置，下一次请求立即生效
"""

from __future__ import annotations

import json
import os
import pickle
import re
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model import build_biencoder, build_crossencoder   # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bm25 import BM25                                    # noqa: E402  (pickle 需要能 import 到该模块)

HERE = Path(__file__).resolve().parent
IDX = HERE / "index"
BERT = "D:/AI_learn/Model/bert-base-chinese"
QWEN = "D:/AI_learn/Model/Qwen3-0.6B"
CE_CKPT = ROOT / "experiments/v2/runs/b1-ce-s2024/ckpt/crossencoder_best.pt"
CFG_PATH = HERE / "config.json"

DEFAULT_CFG = {
    "routes": {"bm25": True, "tfidf": False, "bi4": True, "bi12": False, "qwen3": False, "qwen3emb": True},
    "weights": {"bm25": 0.3, "tfidf": 0.2, "bi4": 0.5, "bi12": 0.4, "qwen3": 0.5, "qwen3emb": 0.6},
    "fusion": "rrf",              # rrf | weighted | cascade
    "rrf_k": 60,
    "topk": 5,
    "recall_n": 50,               # 每路召回条数
    "rerank": True,
    "rerank_n": 20,
    # 阈值来源：in-domain 查询的 CE top1 在 0.65~0.69，out-of-domain 在 0.12~0.44
    # （search/threshold_calibration.json 记录了正/负例分位；这里取能分开两者的最低高阈值）
    "high": 0.60,                 # 高置信阈值（对最终分数）
    "low": 0.42,                  # 低置信阈值
    "fallback": {"low_score": True, "small_gap": True, "no_lexical_overlap": True},
    "min_gap": 0.03,
    "min_overlap": 0.10,          # 与 top1 的字符 bigram 重合率下限
}

if CFG_PATH.exists():
    CFG = {**DEFAULT_CFG, **json.loads(CFG_PATH.read_text(encoding="utf-8"))}
else:
    CFG = dict(DEFAULT_CFG)
    CFG_PATH.write_text(json.dumps(CFG, ensure_ascii=False, indent=2), encoding="utf-8")

STATE = {"bi4": None, "bi12": None, "qwen3": None, "ce": None, "docs": None,
         "bm25": None, "tfidf_vec": None, "tfidf_mat": None, "faiss": {}}
LAT = deque(maxlen=400)
app = FastAPI(title="Text Matching Search")

BIGRAM = lambda s: {re.sub(r"\s+", "", s)[i:i + 2] for i in range(max(1, len(re.sub(r"\s+", "", s)) - 1))}


def overlap(a: str, b: str) -> float:
    A, B = BIGRAM(a), BIGRAM(b)
    return len(A & B) / max(1, len(A))


def load_all():
    import faiss
    t0 = time.time()
    STATE["docs"] = json.loads((IDX / "docs.json").read_text(encoding="utf-8"))
    STATE["bm25"] = pickle.load(open(IDX / "bm25.pkl", "rb"))
    z = np.load(IDX / "tfidf.npz")
    from scipy.sparse import csr_matrix
    STATE["tfidf_mat"] = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    STATE["tfidf_vec"] = pickle.load(open(IDX / "tfidf_vec.pkl", "rb"))
    for name in ("bi4", "bi12", "qwen3", "qwen3emb"):
        p = IDX / f"{name}.npy"
        if p.exists():
            M = np.load(p).astype("float32")
            idx = faiss.IndexFlatIP(M.shape[1])
            idx.add(M)
            STATE["faiss"][name] = idx
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    STATE["dev"] = dev
    tok = AutoTokenizer.from_pretrained(BERT)
    STATE["tok"] = tok
    for name, ck in (("bi4", ROOT / "experiments/v3_hardneg/runs/R1-converge/ckpt/biencoder_triplet_best.pt"),
                     ("bi12", ROOT / "experiments/v2/runs/a3-12l-3ep/ckpt/biencoder_cosine_best.pt")):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        s = c.get("args", {}) or {}
        m = build_biencoder(BERT, pool=s.get("pool", "mean"), num_hidden_layers=s.get("num_hidden_layers", 4))
        m.load_state_dict(c["state_dict"]); STATE[name] = m.to(dev).eval()
    c = torch.load(CE_CKPT, map_location="cpu", weights_only=False)
    m = build_crossencoder(BERT, num_hidden_layers=(c.get("args", {}) or {}).get("num_hidden_layers", 4))
    m.load_state_dict(c["state_dict"]); STATE["ce"] = m.to(dev).eval()
    qtok = AutoTokenizer.from_pretrained(QWEN, trust_remote_code=True)
    qmodel = AutoModel.from_pretrained(QWEN, dtype=torch.float16, trust_remote_code=True).to(dev).eval()
    STATE["qtok"], STATE["qmodel"] = qtok, qmodel
    QEMB = "D:/AI_learn/Model/Qwen3-Embedding-0.6B"
    STATE["etok"] = AutoTokenizer.from_pretrained(QEMB, padding_side="left", trust_remote_code=True)
    STATE["emodel"] = AutoModel.from_pretrained(QEMB, dtype=torch.float16, trust_remote_code=True).to(dev).eval()
    print(f"[load] {time.time()-t0:.0f}s docs={len(STATE['docs'])} faiss={list(STATE['faiss'])}")


@app.on_event("startup")
def _startup():
    load_all()


@torch.no_grad()
def enc_bert(name: str, text: str) -> np.ndarray:
    e = STATE["tok"](text, max_length=64, truncation=True, padding="max_length", return_tensors="pt").to(STATE["dev"])
    v = STATE[name].encode(**e)
    return F.normalize(v, p=2, dim=-1).cpu().numpy().astype("float32")


@torch.no_grad()
def enc_qwen(text: str) -> np.ndarray:
    e = STATE["qtok"](text, max_length=64, truncation=True, padding="max_length", return_tensors="pt").to(STATE["dev"])
    h = STATE["qmodel"](**e).last_hidden_state
    m = e["attention_mask"].unsqueeze(-1).float()
    v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
    return F.normalize(v, p=2, dim=-1).float().cpu().numpy().astype("float32")


@torch.no_grad()
def enc_qwen_emb(text: str) -> np.ndarray:
    """Qwen3-Embedding：last-token pooling（不是 mean），与模型卡一致。"""
    e = STATE["etok"](text, max_length=64, truncation=True, padding="max_length", return_tensors="pt").to(STATE["dev"])
    h = STATE["emodel"](**e).last_hidden_state
    mask = e["attention_mask"]
    left = (mask[:, -1].sum() == mask.shape[0])
    v = h[:, -1] if left else h[torch.arange(h.shape[0]), mask.sum(dim=1) - 1]
    return F.normalize(v, p=2, dim=-1).float().cpu().numpy().astype("float32")


@torch.no_grad()
def ce_scores(pairs, bs=32):
    out = []
    for i in range(0, len(pairs), bs):
        b = pairs[i:i + bs]
        e = STATE["tok"]([p[0] for p in b], [p[1] for p in b], padding=True, truncation=True,
                         max_length=128, return_tensors="pt").to(STATE["dev"])
        logits = STATE["ce"](e["input_ids"], e["attention_mask"], e["token_type_ids"])
        out.extend(torch.softmax(logits, -1)[:, 1].cpu().tolist())
    return out


def route_recall(query: str, name: str, n: int):
    t0 = time.perf_counter()
    if name == "bm25":
        hits = STATE["bm25"].search(query, topk=n)
        scored = [(d, s) for d, s in hits]
    elif name == "tfidf":
        q = STATE["tfidf_vec"].transform([query])
        s = (STATE["tfidf_mat"] @ q.T).toarray().ravel()
        top = np.argpartition(-s, min(n, len(s) - 1))[:n]
        top = top[np.argsort(-s[top])]
        scored = [(int(i), float(s[i])) for i in top if s[i] > 0]
    else:
        if name == "qwen3":
            qv = enc_qwen(query)
        elif name == "qwen3emb":
            qv = enc_qwen_emb(query)
        else:
            qv = enc_bert(name, query)
        D, I = STATE["faiss"][name].search(qv, n)
        scored = [(int(i), float(d)) for i, d in zip(I[0], D[0])]
    return scored, (time.perf_counter() - t0) * 1000


def fuse(results: dict, cfg: dict):
    routes = [r for r in cfg["routes"] if cfg["routes"][r] and r in results]
    if not routes:
        return []
    if cfg["fusion"] == "weighted":
        agg = {}
        for r in routes:
            lst = results[r]
            if not lst:
                continue
            mx = max(s for _, s in lst) or 1.0
            for rank, (d, s) in enumerate(lst):
                agg[d] = agg.get(d, 0.0) + cfg["weights"].get(r, 0.3) * (s / mx)
        return sorted(agg.items(), key=lambda x: -x[1])
    if cfg["fusion"] == "cascade":
        first = routes[0]
        return list(results[first])
    agg = {}
    k = cfg.get("rrf_k", 60)
    for r in routes:
        for rank, (d, s) in enumerate(results[r]):
            agg[d] = agg.get(d, 0.0) + 1.0 / (k + rank + 1)
    return sorted(agg.items(), key=lambda x: -x[1])


class SearchReq(BaseModel):
    query: str
    topk: int | None = None
    overrides: dict | None = None


@app.post("/search")
def search(req: SearchReq):
    cfg = {**CFG, **(req.overrides or {})}
    t_start = time.perf_counter()
    q = (req.query or "").strip()
    if not q:
        return {"query": q, "results": [], "decision": "empty", "message": "请输入查询"}
    routes = [r for r in cfg["routes"] if cfg["routes"][r]]
    results, timings, counts = {}, {}, {}
    for r in routes:
        if r not in ("bm25", "tfidf") and r not in STATE["faiss"]:
            continue
        lst, ms = route_recall(q, r, cfg["recall_n"])
        results[r] = lst
        timings[r] = round(ms, 2)
        counts[r] = len(lst)
    t_recall = (time.perf_counter() - t_start) * 1000

    t1 = time.perf_counter()
    fused = fuse(results, cfg)
    t_fuse = (time.perf_counter() - t1) * 1000

    docs = STATE["docs"]
    cand = fused[:cfg["rerank_n"] if cfg["rerank"] else cfg["topk"]]
    t2 = time.perf_counter()
    if cfg["rerank"] and cand:
        probs = ce_scores([(q, docs[d]["text"]) for d, _ in cand])
        scored = [(d, float(p)) for (d, _), p in zip(cand, probs)]
    else:
        mx = max((s for _, s in cand), default=1.0) or 1.0
        scored = [(d, s / mx) for d, s in cand]
    t_rerank = (time.perf_counter() - t2) * 1000
    scored.sort(key=lambda x: -x[1])

    top = scored[:int(req.topk or cfg["topk"])]
    out = []
    for d, s in top:
        doc = docs[d]
        out.append({"doc_id": d, "text": doc["text"], "score": round(float(s), 4),
                    "overlap": round(overlap(q, doc["text"]), 3),
                    "src": f"{doc['split']}:{doc['row']}:{doc['field']}",
                    "pair_other": doc["pair_other"], "pair_label": doc["pair_label"]})

    decision, message = "match", ""
    fb = cfg["fallback"]
    top1 = out[0]["score"] if out else 0.0
    gap = (out[0]["score"] - out[1]["score"]) if len(out) > 1 else 1.0
    ov = out[0]["overlap"] if out else 0.0
    # 兜底逻辑（修正版）：
    #   低分 → 直接拒绝（无论分差）；
    #   分差/字面重合只在"没到高置信"时才作为拒绝理由 ——
    #   因为语料里有大量同义句，即使匹配正确，top1/top2 分差也可能接近 0。
    reasons = []
    if fb.get("low_score") and top1 < cfg["low"]:
        reasons.append(f"最高分 {top1:.3f} < 低阈值 {cfg['low']}")
    if top1 < cfg["high"]:
        if fb.get("small_gap") and gap < cfg["min_gap"]:
            reasons.append(f"最高分未到 {cfg['high']} 且 top1-top2 分差 {gap:.3f} < {cfg['min_gap']}（分不出谁更像）")
        if fb.get("no_lexical_overlap") and ov < cfg["min_overlap"]:
            reasons.append(f"与 top1 字面重合 {ov:.2f} < {cfg['min_overlap']}（可能不在库里）")
    if reasons:
        decision = "no_match"
        message = "未找到可信结果：" + "；".join(reasons)
    elif top1 < cfg["high"]:
        decision = "gray"
        message = f"灰区：最高分 {top1:.3f} 介于 [{cfg['low']}, {cfg['high']})，建议人工复核"

    total = (time.perf_counter() - t_start) * 1000
    LAT.append(total)
    resp = {"query": q, "decision": decision, "message": message, "results": out,
            "near_misses": [{"text": docs[d]["text"], "score": round(float(s), 4)}
                            for d, s in scored[len(top):len(top) + 3]] if decision == "no_match" else [],
            "latency_ms": {"total": round(total, 1), "recall": round(t_recall, 1),
                           "fusion": round(t_fuse, 2), "rerank": round(t_rerank, 1)},
            "per_route_ms": timings, "per_route_hits": counts, "config_used": cfg}
    return JSONResponse(resp)


@app.get("/stats")
def stats():
    arr = np.array(LAT) if LAT else np.array([0.0])
    return {"n": len(LAT), "p50": round(float(np.percentile(arr, 50)), 1),
            "p95": round(float(np.percentile(arr, 95)), 1),
            "p99": round(float(np.percentile(arr, 99)), 1),
            "last": LAT[-1] if LAT else None, "cfg": CFG,
            "index": json.loads((IDX / "index_meta.json").read_text(encoding="utf-8"))}


@app.get("/admin/config")
def get_cfg():
    return CFG


@app.post("/admin/config")
def set_cfg(new: dict):
    global CFG
    CFG = {**CFG, **new}
    CFG_PATH.write_text(json.dumps(CFG, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "cfg": CFG}


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/admin")
def admin():
    return FileResponse(HERE / "static" / "admin.html")
