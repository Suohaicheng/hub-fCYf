"""E1：三模型堆叠（Bi-12L + Qwen3-Emb + CE），在 train 上训堆叠器，val 上评。

为什么这是本项目唯一可能突破 0.73 的路：
  · 三个信号的错误不重合（语义向量 / 通用向量 / 交互精排）
  · 单模型都在 0.67~0.72，集成通常能再拿 1~3 点
做法：train 上打分 -> 标准化 -> LogisticRegression（3 特征 + 交互项）-> val 评测 + 配对 bootstrap
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "v3_hardneg"))
sys.path.insert(0, str(ROOT / "src"))
from lib_v3 import find_threshold, load_jsonl
from model import build_biencoder, build_crossencoder
from analyze_rounds import paired_delta

BERT = "D:/AI_learn/Model/bert-base-chinese"
BI12 = ROOT / "experiments/v2/runs/a3-12l-3ep/ckpt/biencoder_cosine_best.pt"
CE = ROOT / "experiments/v2/runs/b1-ce-s2024/ckpt/crossencoder_best.pt"
QEMB = "D:/AI_learn/Model/Qwen3-Embedding-0.6B"
OUT = ROOT / "experiments/v5/runs/stack-e1"
OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def score_bi12(rows, tok, model, bs=64, maxlen=64):
    out = []
    for i in range(0, len(rows), bs):
        b = rows[i:i + bs]
        ea = tok([r["sentence1"] for r in b], padding=True, truncation=True, max_length=maxlen, return_tensors="pt").to(dev)
        eb = tok([r["sentence2"] for r in b], padding=True, truncation=True, max_length=maxlen, return_tensors="pt").to(dev)
        va, vb = model.encode(**ea), model.encode(**eb)
        out.extend(F.cosine_similarity(va, vb).cpu().tolist())
    return np.array(out)


@torch.no_grad()
def score_ce(rows, tok, model, bs=64, maxlen=128):
    out = []
    for i in range(0, len(rows), bs):
        b = rows[i:i + bs]
        e = tok([r["sentence1"] for r in b], [r["sentence2"] for r in b], padding=True,
                truncation=True, max_length=maxlen, return_tensors="pt").to(dev)
        out.extend(torch.softmax(model(e["input_ids"], e["attention_mask"], e["token_type_ids"]), -1)[:, 1].cpu().tolist())
    return np.array(out)


@torch.no_grad()
def score_qemb(rows, tok, model, bs=32, maxlen=64):
    def emb(texts):
        chunks = []
        for i in range(0, len(texts), bs):
            e = tok(texts[i:i + bs], padding=True, truncation=True, max_length=maxlen, return_tensors="pt").to(dev)
            h = model(**e).last_hidden_state
            m = e["attention_mask"]
            left = (m[:, -1].sum() == m.shape[0])
            v = h[:, -1] if left else h[torch.arange(h.shape[0]), m.sum(dim=1) - 1]
            chunks.append(F.normalize(v, p=2, dim=-1).float().cpu())
        return torch.cat(chunks)
    a = emb([r["sentence1"] for r in rows])
    b = emb([r["sentence2"] for r in rows])
    return F.cosine_similarity(a, b).numpy()


def metrics(y, s, thr):
    p = (s >= thr).astype(int)
    return {"thr": float(thr), "acc": float(accuracy_score(y, p)),
            "f1pos": float(f1_score(y, p, average="binary", zero_division=0)),
            "f1w": float(f1_score(y, p, average="weighted", zero_division=0)),
            "auc": float(roc_auc_score(y, s))}


def main():
    train = load_jsonl(ROOT / "data/afqmc/train.jsonl")
    val = load_jsonl(ROOT / "data/afqmc/validation.jsonl")
    ytr = np.array([int(r["label"]) for r in train])
    yva = np.array([int(r["label"]) for r in val])
    print(f"train {len(train)}  val {len(val)}")

    tok = AutoTokenizer.from_pretrained(BERT)
    ck = torch.load(BI12, map_location="cpu", weights_only=False)
    s = ck.get("args", {}) or {}
    bi = build_biencoder(BERT, pool=s.get("pool", "mean"), num_hidden_layers=s.get("num_hidden_layers", 12)).to(dev).eval()
    bi.load_state_dict(ck["state_dict"])
    ck2 = torch.load(CE, map_location="cpu", weights_only=False)
    ce = build_crossencoder(BERT, num_hidden_layers=(ck2.get("args", {}) or {}).get("num_hidden_layers", 4)).to(dev).eval()
    ce.load_state_dict(ck2["state_dict"])
    qtok = AutoTokenizer.from_pretrained(QEMB, padding_side="left", trust_remote_code=True)
    qm = AutoModel.from_pretrained(QEMB, dtype=torch.float16, trust_remote_code=True).to(dev).eval()

    import time
    t0 = time.time()
    Xtr = np.stack([score_bi12(train, tok, bi), score_qemb(train, qtok, qm), score_ce(train, tok, ce)], axis=1)
    print(f"train 打分完成 {time.time()-t0:.0f}s")
    Xva = np.stack([score_bi12(val, tok, bi), score_qemb(val, qtok, qm), score_ce(val, tok, ce)], axis=1)
    np.savez_compressed(OUT / "scores.npz", Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva)

    names = ["bi12", "qwen3emb", "ce"]
    print("\n单模型（val，阈值重搜）：")
    singles = {}
    for j, n in enumerate(names):
        thr, _ = find_threshold(yva, Xva[:, j])
        singles[n] = metrics(yva, Xva[:, j], thr)
        print(f"  {n:10s} " + json.dumps({k: round(v, 4) for k, v in singles[n].items()}))

    # 堆叠：标准化 + 3 特征 + 两两交互
    sc = StandardScaler().fit(Xtr)
    def feats(X):
        Z = sc.transform(X)
        return np.hstack([Z, Z[:, 0:1] * Z[:, 1:2], Z[:, 0:1] * Z[:, 2:3], Z[:, 1:2] * Z[:, 2:3]])
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(feats(Xtr), ytr)
    pva = lr.predict_proba(feats(Xva))[:, 1]
    thr, _ = find_threshold(yva, pva)
    stack = metrics(yva, pva, thr)
    print(f"\n堆叠(stack)  " + json.dumps({k: round(v, 4) for k, v in stack.items()}))

    # 简单加权融合对照（网格搜索权重，只在 val 上，标注为乐观口径）
    best = (-1, None)
    for w1 in np.arange(0, 1.01, 0.1):
        for w2 in np.arange(0, 1.01 - w1, 0.1):
            w3 = 1 - w1 - w2
            s = w1 * Xva[:, 0] + w2 * Xva[:, 1] + w3 * Xva[:, 2]
            t, _ = find_threshold(yva, s)
            m = metrics(yva, s, t)
            if m["f1pos"] > best[0]:
                best = (m["f1pos"], (round(w1, 2), round(w2, 2), round(w3, 2)), m)
    print(f"加权融合(w*)  " + json.dumps({k: round(v, 4) for k, v in best[2].items()}) + f"  weights={best[1]}")

    # 显著性：堆叠 vs 最好的单模型（Bi-12L）
    d = paired_delta(yva, Xva[:, 0], singles["bi12"]["thr"], pva, stack["thr"])
    print("\n配对 bootstrap（stack − bi12）：")
    for k in ("acc", "f1_pos", "auc"):
        print(f"  d{k}: {d[k]['mean']:+.4f} [{d[k]['lo']:+.4f},{d[k]['hi']:+.4f}]")

    (OUT / "metrics.json").write_text(json.dumps({
        "singles": singles, "stack": stack,
        "weighted_fusion": {"weights": best[1], "metrics": best[2]},
        "coef": lr.coef_.tolist(), "scaler_mean": sc.mean_.tolist(), "scaler_std": sc.scale_.tolist(),
        "paired_stack_vs_bi12": {k: d[k] for k in ("acc", "f1_pos", "auc")},
        "note": "堆叠器在 train 上训练（34,334），val 上按 weighted-F1 重搜阈值；加权融合权重是在 val 上网格搜的，属乐观口径，仅作对照"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
