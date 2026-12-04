#!/usr/bin/env python
"""把 Qwen3-0.6B 当通用句向量模型做 zero-shot 评估（本机没有专用 embedding 模型）。

口径：取最后一层 hidden state，按 attention_mask 做 mean pooling，L2 归一化，
余弦相似度 + 在 val 上搜阈值（与 BERT 路线完全同口径）。
注意：Qwen3 是生成式 LM，不是 text-embedding 模型；这只是"没有 bge/gte/m3e 时的替代"。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "src"))
from lib_v3 import find_threshold, load_jsonl, metrics_at    # noqa: E402

MODEL = "D:/AI_learn/Model/Qwen3-0.6B"


@torch.no_grad()
def embed(model, tok, texts, device, bs=16, max_length=64):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_length,
                  return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state          # (B,L,H)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        v = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        out.append(F.normalize(v, p=2, dim=-1).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--data_dir", default=str(HERE.parent.parent / "data/afqmc"))
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--max_length", type=int, default=64)
    args = ap.parse_args()

    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(Path(args.data_dir) / "validation.jsonl")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, dtype=torch.float16, trust_remote_code=True).to(device).eval()
    print(f"model={args.model} device={device}")

    ea = embed(model, tok, [r["sentence1"] for r in rows], device, max_length=args.max_length)
    eb = embed(model, tok, [r["sentence2"] for r in rows], device, max_length=args.max_length)
    sims = F.cosine_similarity(ea, eb).numpy()
    labels = np.array([int(r["label"]) for r in rows])
    thr, _ = find_threshold(labels, sims)
    m = metrics_at(labels, sims, thr)
    m.update({"model": args.model, "pooling": "mean", "zero_shot": True,
              "note": "Qwen3-0.6B 生成式 LM 的 mean-pool 句向量；非专用 embedding 模型"})
    (out / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(out / "sims.npz", sims=sims, labels=labels)
    print(json.dumps({k: v for k, v in m.items() if isinstance(v, (int, float, str))},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
