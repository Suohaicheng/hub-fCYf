"""用 Qwen3-Embedding-0.6B 为语料建向量（last-token pooling）。"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
IDX = HERE / "index"
MODEL = "D:/AI_learn/Model/Qwen3-Embedding-0.6B"

def last_token_pool(h, mask):
    left = (mask[:, -1].sum() == mask.shape[0])
    if left: return h[:, -1]
    idx = mask.sum(dim=1) - 1
    return h[torch.arange(h.shape[0]), idx]

@torch.no_grad()
def main():
    import json
    docs = json.loads((IDX / "docs.json").read_text(encoding="utf-8"))
    texts = [d["text"] for d in docs]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left", trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL, dtype=torch.float16, trust_remote_code=True).to(dev).eval()
    out = []
    bs = 32
    for i in range(0, len(texts), bs):
        e = tok(texts[i:i+bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
        v = last_token_pool(model(**e).last_hidden_state, e["attention_mask"])
        out.append(F.normalize(v, p=2, dim=-1).float().cpu().numpy())
        if i % 8000 == 0:
            print(f"{i}/{len(texts)}", flush=True)
    M = np.concatenate(out).astype("float32")
    np.save(IDX / "qwen3emb.npy", M)
    print("saved", M.shape)

main()
