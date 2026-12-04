#!/usr/bin/env python
"""离线建索引：BM25 / TF-IDF / 三路向量（Bi4、Bi12、Qwen3-0.6B）。

语料：AFQMC train+val 里去重后的 sentence2（约 2.8 万句），每条记录来源行号，
方便结果卡片展示"这句话原本属于哪一对、标签是什么"。
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "v3_hardneg"))
from model import build_biencoder           # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bm25 import BM25                        # noqa: E402

IDX = Path(__file__).resolve().parent / "index"
BERT = "D:/AI_learn/Model/bert-base-chinese"
QWEN = "D:/AI_learn/Model/Qwen3-0.6B"


def norm_tokens(text):
    text = re.sub(r"\s+", "", text)
    return [text[i:i + 2] for i in range(len(text) - 1)] or [text]





def build_corpus():
    seen, docs = set(), []
    for split in ("train", "validation"):
        path = ROOT / "data" / "afqmc" / f"{split}.jsonl"
        for ln, line in enumerate(open(path, encoding="utf-8")):
            if not line.strip():
                continue
            r = json.loads(line)
            for field in ("sentence2", "sentence1"):
                t = r[field]
                if t in seen:
                    continue
                seen.add(t)
                docs.append({"text": t, "split": split, "row": ln, "field": field,
                             "pair_label": int(r["label"]),
                             "pair_other": r["sentence1"] if field == "sentence2" else r["sentence2"]})
    return docs


@torch.no_grad()
def embed_bert(ckpt, texts, device, bs=128):
    tok = AutoTokenizer.from_pretrained(BERT)
    model = build_biencoder(BERT, pool="mean", num_hidden_layers=4)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    saved = ck.get("args", {}) or {}
    model = build_biencoder(BERT, pool=saved.get("pool", "mean"),
                            num_hidden_layers=saved.get("num_hidden_layers", 4))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    out = []
    for i in range(0, len(texts), bs):
        e = tok(texts[i:i + bs], padding=True, truncation=True, max_length=64,
                return_tensors="pt").to(device)
        out.append(model.encode(**e).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out).astype("float32")


@torch.no_grad()
def embed_qwen(texts, device, bs=32):
    tok = AutoTokenizer.from_pretrained(QWEN, trust_remote_code=True)
    model = AutoModel.from_pretrained(QWEN, dtype=torch.float16, trust_remote_code=True).to(device).eval()
    out = []
    for i in range(0, len(texts), bs):
        e = tok(texts[i:i + bs], padding=True, truncation=True, max_length=64,
                return_tensors="pt").to(device)
        h = model(**e).last_hidden_state
        m = e["attention_mask"].unsqueeze(-1).float()
        v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        out.append(F.normalize(v, p=2, dim=-1).float().cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out).astype("float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(IDX))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stage", default="all", choices=["all", "lexical", "vectors"],
                    help="lexical=BM25+TFIDF（CPU 可跑）；vectors=三路向量（需要 GPU）")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    docs = build_corpus()
    if args.limit:
        docs = docs[:args.limit]
    texts = [d["text"] for d in docs]
    print(f"语料 {len(docs):,} 条")
    (out / "docs.json").write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")

    if args.stage in ("all", "lexical"):
        bm = BM25(texts)
        pickle.dump(bm, open(out / "bm25.pkl", "wb"))
        print(f"BM25 建好 {time.time()-t0:.0f}s")
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 2), min_df=2, sublinear_tf=True)
        X = vec.fit_transform(texts)
        np.savez_compressed(out / "tfidf.npz", data=X.data, indices=X.indices, indptr=X.indptr, shape=X.shape)
        pickle.dump(vec, open(out / "tfidf_vec.pkl", "wb"))
        print(f"TF-IDF 建好 {time.time()-t0:.0f}s  shape={X.shape}")
    if args.stage == "lexical":
        print("lexical 阶段完成（向量索引未建）")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import faiss
    specs = [("bi4", ROOT / "experiments/v3_hardneg/runs/R1-converge/ckpt/biencoder_triplet_best.pt", "bert"),
             ("bi12", ROOT / "experiments/v2/runs/a3-12l-3ep/ckpt/biencoder_cosine_best.pt", "bert")]
    # 注意：faiss 的 C++ 文件层在 Windows 上不支持中文路径（FileIOWriter 会 "No such file"），
    # 所以这里只存 .npy 向量，启动时在内存里建 IndexFlatIP（7.6 万条 add 只需 ~0.5s）。
    for name, ckpt, kind in specs:
        t1 = time.time()
        M = embed_bert(ckpt, texts, device)
        np.save(out / f"{name}.npy", M)
        print(f"{name} 建好 {time.time()-t1:.0f}s shape={M.shape}")

    t1 = time.time()
    Q = embed_qwen(texts, device)
    np.save(out / "qwen3.npy", Q)
    print(f"qwen3 建好 {time.time()-t1:.0f}s shape={Q.shape}")

    (out / "index_meta.json").write_text(json.dumps({
        "n_docs": len(docs), "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "routes": {"bm25": "char-2gram BM25(k1=1.2,b=0.75)", "tfidf": "char-2gram TF-IDF cosine",
                   "bi4": "BiEncoder 4L triplet (R1-converge)", "bi12": "BiEncoder 12L cosine 3ep",
                   "qwen3": "Qwen3-0.6B mean-pool (通用编码器，非专用 embedding 模型)"},
        "dim": {"bi4": 768, "bi12": 768, "qwen3": 1024},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"全部完成 {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
