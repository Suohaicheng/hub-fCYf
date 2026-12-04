"""「Bi 召回 + Cross 精排」两阶段流水线验证（在验证集上量化召回/精排收益）

思路：
  1. 用训练好的 BiEncoder 把验证集两侧句子离线编码成向量（可预计算 → 可上 ANN 索引）
  2. 每个 s1 在候选池里按余弦相似度取 top-k
  3. 用 CrossEncoder 只对 top-k 重新打分（每对一次前向，无法预计算）
  4. 比较：纯 Bi 召回 vs Bi 召回 + Cross 精排 的 top-1 命中率、耗时

用法：python src/rerank_demo.py --topk 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import dataio, models  # noqa: E402

torch.set_num_threads(4)
DEVICE = "cpu"


def load_ckpt(run: str, arch: str):
    d = ROOT / "outputs" / "runs" / run
    cfg = json.load(open(d / "config.json", encoding="utf-8"))
    ck = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
    m = models.build(arch, cfg["backbone_path"], cfg["layers"]).to(DEVICE)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck["threshold"], cfg


@torch.no_grad()
def encode_texts(model, tok, texts, max_len=48, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], truncation=True, max_length=max_len,
                padding="max_length", return_tensors="pt")
        kw = dataio.move(dict(b), DEVICE, model.model_type)
        out.append(model.encode(**kw).cpu().numpy())
    return np.vstack(out)


@torch.no_grad()
def cross_scores(model, tok, pairs, max_len=48, bs=64):
    s1 = [p[0] for p in pairs]
    s2 = [p[1] for p in pairs]
    out = []
    for i in range(0, len(pairs), bs):
        b = dataio.encode_pairs(tok, s1[i:i + bs], s2[i:i + bs], max_len)
        b = dataio.move({k: v for k, v in b.items()}, DEVICE, model.model_type)
        logits = model(**b)
        out.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--bi_run", default="bi_bert12L_10k")
    ap.add_argument("--cross_run", default="cross_bert12L_10k")
    ap.add_argument("--max_len", type=int, default=48)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    va = dataio.load_jsonl(dataio.DATA_DIR / "validation.jsonl")
    s1_all = [r["sentence1"] for r in va]
    s2_all = [r["sentence2"] for r in va]
    y = np.array([r["label"] for r in va])

    bi, bi_th, cfg_bi = load_ckpt(args.bi_run, "bi")
    cross, cross_th, cfg_cross = load_ckpt(args.cross_run, "cross")
    tok = AutoTokenizer.from_pretrained(cfg_bi["backbone_path"])

    print("encode s1/s2 ...", flush=True)
    t0 = time.time()
    E1 = encode_texts(bi, tok, s1_all, args.max_len)
    E2 = encode_texts(bi, tok, s2_all, args.max_len)
    encode_s = time.time() - t0
    print(f"  done {encode_s:.1f}s", flush=True)

    # 召回：每个 s1 对全部候选 s2 打分（对称相似度，生产上换成 ANN）
    print("retrieve topk ...", flush=True)
    t0 = time.time()
    sim = E1 @ E2.T
    topk = np.argsort(-sim, axis=1)[:, :args.topk]
    recall_s = time.time() - t0
    print(f"  done {recall_s:.2f}s", flush=True)

    # 纯 Bi：top-1 命中率 + recall@k（正确配对是否落在候选集内）
    n_pos = int((y == 1).sum())
    pos_idx = np.where(y == 1)[0]
    top1 = topk[:, 0]
    bi_hit_rate = ((top1 == np.arange(len(va))) & (y == 1)).sum() / n_pos
    bi_recall_at_k = (topk[pos_idx] == pos_idx[:, None]).any(1).mean()

    # 精排：只用 CrossEncoder 重打 top-k
    print("cross rerank ...", flush=True)
    t0 = time.time()
    pairs = [(s1_all[i], s2_all[j]) for i in range(len(va)) for j in topk[i]]
    scores = cross_scores(cross, tok, pairs, args.max_len).reshape(len(va), args.topk)
    print(f"  done {time.time()-t0:.1f}s", flush=True)
    rerank_s = time.time() - t0
    best_j = topk[np.arange(len(va)), scores.argmax(1)]
    hits_rr = (best_j == np.arange(len(va))) & (y == 1)
    rr_hit_rate = hits_rr.sum() / n_pos

    # 纯 Cross 全量打分（不计成本地精排全库）作上限参照
    print("cross full-scan baseline ...", flush=True)
    t0 = time.time()
    full_scores = cross_scores(cross, tok, [(s1_all[i], s2_all[i]) for i in range(len(va))], args.max_len)
    full_s = time.time() - t0
    fp = int((full_scores >= cross_th).sum())

    out = {
        "note": ("验证集 4316 对里把全部 s2 当检索库：正例的 s1 应召回自己对应的 s2。"
                 "cross_rerank_topk_s 是 4316×topk 对的重排耗时，cross_full_scan_pairs_s 是全库精排的对照。"
                 "本脚本对 BLAS 多线程敏感（此机器 MKL 多线程会段错误），必须单线程运行。"),
        "n_val": len(va), "n_pos": n_pos, "topk": args.topk,
        "bi_top1_hit_rate": float(bi_hit_rate),
        "bi_recall_at_k": float(bi_recall_at_k),
        "bi_plus_cross_rerank_hit_rate": float(rr_hit_rate),
        "bi_plus_cross_rerank_at1_hit_rate": float(rr_hit_rate),
        "recall_gain_pp": float((rr_hit_rate - bi_hit_rate) * 100),
        "candidate_size": len(va),
        "time": {
            "bi_encode_all_s": round(encode_s, 2),
            "bi_retrieve_s": round(recall_s, 3),
            "cross_rerank_topk_s": round(rerank_s, 2),
            "cross_rerank_pairs": len(pairs),
            "cross_full_scan_pairs_s": round(full_s, 2),
        },
        "cross_positive_rate_at_threshold": fp / len(va),
        "params": {"bi": cfg_bi["params_m"], "cross": cfg_cross["params_m"]},
        "models": {"bi": args.bi_run, "cross": args.cross_run},
    }
    p = ROOT / "outputs" / "report" / "rerank_demo.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
