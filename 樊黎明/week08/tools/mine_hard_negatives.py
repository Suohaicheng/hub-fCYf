# -*- coding: utf-8 -*-
"""
难负例挖掘 —— 把 BiEncoder 的「召回」变成 CrossEncoder 的「训练信号」

为什么需要这个脚本（教学重点）：
  两阶段级联不是端到端联合训练，而是分步训练：
    BiEncoder（召回） → ANN 索引 → Top-K → CrossEncoder（精排） → 阈值判定
  ANN / Top-K 没有任何可训练参数，真正把两个模型「串」起来的是**难负例**：
  用已经训好的 BiEncoder 在训练集里检索，把「和 query 很像但不是正例」的句子
  挖出来喂给 CrossEncoder。只喂随机负例时，CrossEncoder 学不到细粒度边界。

参数口径（为什么这么做）：
  - 候选库只用**训练集**，绝不能用 validation/test —— 否则级联评估会被泄漏抬高。
  - 候选库同时收 sentence1 和 sentence2（去重），保证 query 自己的向量可直接复用，
    不需要额外编码一遍。
  - 过滤三类「假负例」：query 本身、gold 正例、以及和 gold 正例高度重叠的近同义句
    （BQ / AFQMC 里同义句很多，不剔除会让 CrossEncoder 学反）。

产物（默认写到 data/bq_corpus_hard/）：
  train.jsonl          原始训练集 + 挖掘出的难负例（打乱），可直接给 crossencoder/train.py
  hard_negatives.jsonl 只含难负例，便于单独检查
  validation.jsonl / test.jsonl  从原目录复制，保证 --data_dir 直接可用
  mine_stats.json      本次挖掘的配置与统计

使用方式（在项目根目录下执行）：
  python tools/mine_hard_negatives.py \
      --ckpt outputs/checkpoints/biencoder_cosine_best.pt \
      --data_dir data/bq_corpus --out_dir data/bq_corpus_hard \
      --top_k 30 --hard_per_query 3

  # 然后训练 CrossEncoder：
  python crossencoder/train.py --data_dir data/bq_corpus_hard --epochs 3 \
      --num_hidden_layers 4 --batch_size 32 --seed 42

依赖：
  pip install torch transformers      # faiss-cpu 可选；没装则用 torch 矩阵检索（结果一致）
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import load_jsonl
from common.model import build_biencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path

ROOT         = PROJECT_ROOT
DEFAULT_CKPT = ROOT / "outputs" / "checkpoints" / "biencoder_cosine_best.pt"
DEFAULT_DATA = ROOT / "data" / "bq_corpus"
DEFAULT_OUT  = ROOT / "data" / "bq_corpus_hard"


# ── 近似重复检测 ──────────────────────────────────────────────────────────

def _char_bigrams(text: str) -> set[str]:
    """字符二元组集合；长度为 1 的句子退化为单字集合"""
    if len(text) < 2:
        return set(text)
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _jaccard(a: str, b: str) -> float:
    """字符二元组 Jaccard；用于剔除「换个标点/错别字」的假负例"""
    sa, sb = _char_bigrams(a), _char_bigrams(b)
    if not sa and not sb:
        return 1.0
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


# ── IO ────────────────────────────────────────────────────────────────────

def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ── 模型加载与编码 ────────────────────────────────────────────────────────

def _load_biencoder(ckpt_path: Path, bert_override: str | None, device: torch.device):
    """从 checkpoint 恢复句向量模型；结构参数（pool / 层数）一律读 checkpoint"""
    import transformers

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"checkpoint 不存在：{ckpt_path}\n"
            f"请先训练 BiEncoder（python biencoder/train.py --loss cosine ...），"
            f"或显式传 --ckpt。"
        )

    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved = ckpt.get("args", {})

    bert_path = bert_override or saved.get("bert_path") or str(resolve_model_path(BERT_MODEL_DIR))
    if not Path(bert_path).exists():
        # checkpoint 可能来自另一台机器（绝对路径失效），回退到本地自动解析
        bert_path = str(resolve_model_path(BERT_MODEL_DIR))

    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained(str(bert_path))

    _prev = transformers.logging.get_verbosity()
    transformers.logging.set_verbosity_error()
    model = build_biencoder(
        bert_path=str(bert_path),
        pool=saved.get("pool", "mean"),
        num_hidden_layers=saved.get("num_hidden_layers"),
    )
    transformers.logging.set_verbosity(_prev)

    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    max_length = int(saved.get("max_length", 64))
    return model, tokenizer, max_length, saved


@torch.no_grad()
def _encode(model, tokenizer, texts: list[str], max_length: int,
            batch_size: int, device: torch.device) -> torch.Tensor:
    """批量编码成 L2 归一化向量 [N, H]（模型 encode() 内部已归一化）"""
    chunks = []
    for start in tqdm(range(0, len(texts), batch_size), desc="编码候选库", unit="batch"):
        batch = texts[start:start + batch_size]
        enc = tokenizer(
            batch,
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()
               if k in ("input_ids", "attention_mask", "token_type_ids")}
        chunks.append(model.encode(**enc).cpu())
    return torch.cat(chunks, dim=0)


# ── 检索：优先 FAISS，没装就用 torch 矩阵乘（结果一致）────────────────────

def _build_faiss_index(pool_embs: torch.Tensor):
    try:
        import faiss
        index = faiss.IndexFlatIP(pool_embs.shape[1])
        index.add(pool_embs.numpy())
        return index
    except Exception:
        return None


def _search_topk(index, query_embs: torch.Tensor, pool_embs: torch.Tensor,
                 k: int, batch_size: int = 256) -> list[list[tuple[float, int]]]:
    """返回每个 query 的 [(score, pool_index), ...]，按分数降序"""
    results: list[list[tuple[float, int]]] = []

    if index is not None:
        for start in range(0, len(query_embs), batch_size):
            sims, ids = index.search(query_embs[start:start + batch_size].numpy(), k)
            for row_sims, row_ids in zip(sims, ids):
                results.append([(float(s), int(i)) for s, i in zip(row_sims, row_ids) if i >= 0])
        return results

    for start in tqdm(range(0, len(query_embs), batch_size), desc="检索 Top-K", unit="batch"):
        sim = query_embs[start:start + batch_size] @ pool_embs.T
        vals, ids = sim.topk(k, dim=1)
        for row_vals, row_ids in zip(vals.tolist(), ids.tolist()):
            results.append(list(zip(row_vals, row_ids)))
    return results


# ── 参数解析 ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="用 BiEncoder 的 Top-K 召回挖掘 CrossEncoder 难负例")
    parser.add_argument("--ckpt",          default=str(DEFAULT_CKPT), type=str,
                        help="BiEncoder checkpoint（默认 outputs/checkpoints/biencoder_cosine_best.pt）")
    parser.add_argument("--bert_path",     default=None, type=str,
                        help="分词器所在目录；None = 读 checkpoint 里训练时的路径，失效则自动解析 roberta")
    parser.add_argument("--data_dir",      default=str(DEFAULT_DATA), type=str,
                        help="原始数据目录（必须含 train.jsonl 或 train_sample*.jsonl）")
    parser.add_argument("--out_dir",       default=str(DEFAULT_OUT), type=str,
                        help="输出目录（会写入 train.jsonl / hard_negatives.jsonl，并复制 val/test）")
    parser.add_argument("--top_k",         default=30, type=int, help="每条 query 的召回深度")
    parser.add_argument("--hard_per_query", default=3, type=int, help="每条 query 保留的难负例数量")
    parser.add_argument("--min_score",     default=0.0, type=float,
                        help="低于该余弦分数的候选不作为难负例（避免挖到完全不相关的句子）")
    parser.add_argument("--dup_thr",       default=0.8, type=float,
                        help="与 query 或正例的字符二元组 Jaccard ≥ 该值时视为近似重复，跳过")
    parser.add_argument("--max_length",    default=None, type=int,
                        help="编码最大长度；None = 读 checkpoint 里训练时的值（通常 64）")
    parser.add_argument("--batch_size",    default=64, type=int)
    parser.add_argument("--limit",         default=0, type=int,
                        help="只处理前 N 条训练数据（0 = 全部；用于快速自检）")
    parser.add_argument("--seed",          default=42, type=int)
    parser.add_argument("--device",        default=None, type=str, help="cuda / cpu；None = 自动")
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    device   = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # ── 1) 读训练数据（兼容 train_sample_10k.jsonl）────────────────────────
    from common.data import resolve_train_file
    train_path = resolve_train_file(data_dir)
    rows = load_jsonl(train_path)
    if args.limit > 0:
        rows = rows[:args.limit]
    rows = [{"sentence1": str(r.get("sentence1", "")).strip(),
             "sentence2": str(r.get("sentence2", "")).strip(),
             "label": int(r.get("label", 0))}
            for r in rows]
    rows = [r for r in rows if r["sentence1"] and r["sentence2"]]
    if not rows:
        raise ValueError(f"训练数据为空：{train_path}")

    print("=" * 70)
    print("难负例挖掘（BiEncoder Top-K → CrossEncoder 训练集）")
    print("=" * 70)
    print(f"设备     : {device}")
    print(f"训练文件 : {train_path}（{len(rows):,} 条）")
    print(f"输出目录 : {out_dir}")

    # ── 2) 候选库：训练集两侧句子去重 ──────────────────────────────────────
    text_to_idx: dict[str, int] = {}
    pool_texts: list[str] = []
    for r in rows:
        for key in ("sentence1", "sentence2"):
            text = r[key]
            if text not in text_to_idx:
                text_to_idx[text] = len(pool_texts)
                pool_texts.append(text)
    print(f"候选库   : {len(pool_texts):,} 条唯一文本")

    # ── 3) 编码候选库（query 的向量直接从池子里查，不重复编码）────────────
    model, tokenizer, saved_max_length, saved = _load_biencoder(
        Path(args.ckpt), args.bert_path, device
    )
    max_length = args.max_length or saved_max_length
    print(f"模型     : pool={saved.get('pool', 'mean')}  "
          f"layers={saved.get('num_hidden_layers')}  max_length={max_length}")

    pool_embs = _encode(model, tokenizer, pool_texts, max_length, args.batch_size, device)

    # ── 4) 每条唯一 query 检索一次 Top-K ──────────────────────────────────
    query_texts = [r["sentence1"] for r in rows]
    unique_queries = list(dict.fromkeys(query_texts))
    query_embs = pool_embs[[text_to_idx[q] for q in unique_queries]]

    index = _build_faiss_index(pool_embs)
    if index is None:
        print("检索     : FAISS 未安装，使用 torch 矩阵检索（结果一致，仅速度略慢）")
    else:
        print("检索     : FAISS IndexFlatIP（向量已归一化，内积 = 余弦）")

    k = max(1, min(args.top_k, len(pool_texts)))
    ranked = _search_topk(index, query_embs, pool_embs, k, batch_size=256)
    ranked_by_query = dict(zip(unique_queries, ranked))

    # ── 5) 过滤假负例，产出难负例对 ────────────────────────────────────────
    original_pairs = {(r["sentence1"], r["sentence2"]) for r in rows}
    mined_pairs: set[tuple[str, str]] = set()
    hard_rows: list[dict] = []
    scores: list[float] = []
    skipped_dup = skipped_score = 0

    for r in tqdm(rows, desc="挖掘难负例", unit="条"):
        query    = r["sentence1"]
        positive = r["sentence2"]
        taken    = 0

        for score, pool_idx in ranked_by_query[query]:
            if score < args.min_score:
                skipped_score += 1
                break
            cand = pool_texts[pool_idx]

            if cand == query or cand == positive:
                continue
            if (query, cand) in original_pairs or (query, cand) in mined_pairs:
                continue
            if _jaccard(cand, positive) >= args.dup_thr or _jaccard(cand, query) >= args.dup_thr:
                skipped_dup += 1
                continue

            mined_pairs.add((query, cand))
            hard_rows.append({
                "sentence1": query,
                "sentence2": cand,
                "label": 0,
                "score": round(float(score), 4),
            })
            scores.append(float(score))
            taken += 1
            if taken >= args.hard_per_query:
                break

    # ── 6) 写盘：难负例 + 原始训练集 + 复制 val/test ───────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "hard_negatives.jsonl", hard_rows)

    combined = rows + hard_rows
    random.Random(args.seed).shuffle(combined)
    _write_jsonl(out_dir / "train.jsonl", combined)

    for split in ("validation.jsonl", "test.jsonl"):
        src = data_dir / split
        dst = out_dir / split
        if src.exists() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    elapsed = time.time() - t0
    stats = {
        "argv": sys.argv,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "train_file": str(train_path),
        "train_rows": len(rows),
        "unique_queries": len(unique_queries),
        "pool_size": len(pool_texts),
        "mined_pairs": len(hard_rows),
        "avg_hard_per_query": round(len(hard_rows) / max(1, len(rows)), 3),
        "skipped_near_dup": skipped_dup,
        "skipped_by_min_score": skipped_score,
        "score": {
            "min": round(min(scores), 4) if scores else None,
            "mean": round(sum(scores) / len(scores), 4) if scores else None,
            "max": round(max(scores), 4) if scores else None,
        },
        "elapsed_s": round(elapsed, 1),
    }
    with open(out_dir / "mine_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # ── 7) 汇总 ───────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"挖掘完成：{len(hard_rows):,} 条难负例 / {len(rows):,} 条 query"
          f"（平均 {stats['avg_hard_per_query']} 条/query）")
    if scores:
        print(f"难负例分数：min={min(scores):.4f}  mean={sum(scores) / len(scores):.4f}  max={max(scores):.4f}")
    print(f"跳过      ：近似重复 {skipped_dup} 次，低于 min_score {skipped_score} 次")
    print(f"输出      ：{out_dir}")
    print(f"  train.jsonl           {len(combined):,} 条（原始 + 难负例）")
    print(f"  hard_negatives.jsonl  {len(hard_rows):,} 条")
    print(f"  mine_stats.json")
    print(f"\n下一步：python crossencoder/train.py --data_dir {out_dir} --epochs 3 "
          f"--num_hidden_layers 4 --batch_size 32 --seed 42")
    print(f"耗时：{elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
