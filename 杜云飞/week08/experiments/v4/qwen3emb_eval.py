"""用 Qwen3-Embedding-0.6B（专用向量模型）做 zero-shot 句对打分。

与 Qwen3-0.6B（生成式 LM）的区别：
  · 专用 embedding 模型用 **last-token pooling**（不是 mean pooling）
  · 支持 query instruction（这里做对称相似度，不加 instruction）
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "v3_hardneg"))
from lib_v3 import find_threshold, load_jsonl, metrics_at

MODEL = "D:/AI_learn/Model/Qwen3-Embedding-0.6B"


def last_token_pool(h, mask):
    left = (mask[:, -1].sum() == mask.shape[0])
    if left:
        return h[:, -1]
    idx = mask.sum(dim=1) - 1
    return h[torch.arange(h.shape[0]), idx]


@torch.no_grad()
def embed(model, tok, texts, device, bs=16, max_length=64):
    out = []
    for i in range(0, len(texts), bs):
        e = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_length,
                return_tensors="pt").to(device)
        h = model(**e).last_hidden_state
        v = last_token_pool(h, e["attention_mask"])
        out.append(F.normalize(v, p=2, dim=-1).float().cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--max_length", type=int, default=64)
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(ROOT / "data/afqmc/validation.jsonl")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left", trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, dtype=torch.float16, trust_remote_code=True).to(dev).eval()
    print(f"model={args.model} dev={dev}")
    ea = embed(model, tok, [r["sentence1"] for r in rows], dev, max_length=args.max_length)
    eb = embed(model, tok, [r["sentence2"] for r in rows], dev, max_length=args.max_length)
    sims = F.cosine_similarity(ea, eb).numpy()
    labels = np.array([int(r["label"]) for r in rows])
    thr, _ = find_threshold(labels, sims)
    m = metrics_at(labels, sims, thr)
    m.update({"model": args.model, "pooling": "last_token", "zero_shot": True})
    out.joinpath("metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(out / "sims.npz", sims=sims, labels=labels)
    print(json.dumps({k: v for k, v in m.items() if isinstance(v, (int, float, str))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
