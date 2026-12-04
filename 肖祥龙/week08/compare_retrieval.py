"""在同一个 AFQMC 候选库上比较检索流水线，可加入 BM25 前置筛选。"""

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import transformers

from retrieval import CODE_ROOT, DEFAULT_FUSION_K, RRF_BI_WEIGHT, RRF_OFFSET, RetrievalService
from common.data import load_jsonl
from common.model_paths import resolve_model_path

STUDY_ROOT = Path(__file__).resolve().parent
CKPT_ROOT = CODE_ROOT / "outputs" / "checkpoints"
DATA_PATH = CODE_ROOT / "data" / "afqmc" / "validation.jsonl"
METHODS = ("bi_only", "cross_only", "bi_then_cross", "bi_cross_rrf")
BM25_METHOD = "bm25_bi_cross_rrf"


def build_benchmark(rows, query_count, candidate_count, seed):
    if min(query_count, candidate_count) < 1:
        raise ValueError("查询数和候选数必须为正整数")
    corpus = set()
    positives = defaultdict(set)
    for row in rows:
        query, document = row["sentence1"], row["sentence2"]
        corpus.add(document)
        if int(row["label"]) == 1:
            positives[query].add(document)
    if query_count > len(positives) or candidate_count > len(corpus):
        raise ValueError(f"最多可选 {len(positives)} 个查询、{len(corpus)} 条候选")
    rng = random.Random(seed)
    queries = rng.sample(sorted(positives), query_count)
    gold = set().union(*(positives[query] for query in queries))
    if candidate_count < len(gold):
        raise ValueError(f"候选数不足以容纳 {len(gold)} 条已知正例")
    distractors = rng.sample(sorted(corpus - gold), candidate_count - len(gold))
    texts = sorted(gold.union(distractors))
    documents = [{"id": f"d{index:05d}", "text": text} for index, text in enumerate(texts, 1)]
    id_by_text = {doc["text"]: doc["id"] for doc in documents}
    relevant = {query: {id_by_text[text] for text in positives[query]} for query in queries}
    return documents, relevant


def ranking_metrics(ranking, relevant, k):
    positions = [
        rank for rank, doc_id in enumerate(ranking[:k], start=1) if doc_id in relevant
    ]
    ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return {
        f"recall@{k}": len(positions) / len(relevant),
        f"mrr@{k}": 1 / positions[0] if positions else 0.0,
        f"ndcg@{k}": sum(1 / math.log2(rank + 1) for rank in positions) / ideal_dcg,
    }


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate(service, relevant_by_query, device, top_k, recall_k, fusion_k, bm25_k=None):
    recall_depths = {"bi_then_cross": recall_k, "bi_cross_rrf": fusion_k}
    methods = METHODS if bm25_k is None else (*METHODS, BM25_METHOD)

    def run(method, query):
        if method == "bi_only":
            return service.search(query, k=top_k), {}, 0
        if method == "cross_only":
            return service.search_cross(query, k=top_k), {}, len(service.documents)
        if method == BM25_METHOD:
            lexical, recalled = service.retrieve_bm25_then_bi(query, bm25_k=bm25_k, recall_k=fusion_k)
            stages = {
                f"bm25_recall@{bm25_k}": set(lexical),
                f"bm25_then_bi_recall@{fusion_k}": {hit["id"] for hit in recalled},
            }
            return service.rerank_fused(query, recalled, k=top_k), stages, len(recalled)
        recalled = service.search(query, k=recall_depths[method])
        rank = service.rerank_fused if method == "bi_cross_rrf" else service.rerank
        stages = {f"recall@{recall_depths[method]}": {hit["id"] for hit in recalled}}
        return rank(query, recalled, k=top_k), stages, len(recalled)

    queries = list(relevant_by_query)
    warmup_count = min(5, len(queries))
    for query in queries[:warmup_count]:
        for method in methods:
            run(method, query)
    synchronize(device)

    samples = {method: [] for method in methods}
    recall_stage = defaultdict(list)
    per_query = []
    for index, query in enumerate(queries, start=1):
        relevant = relevant_by_query[query]
        detail = {"query": query, "relevant_ids": sorted(relevant)}
        for offset in range(len(methods)):
            method = methods[(index - 1 + offset) % len(methods)]
            synchronize(device)
            started = time.perf_counter()
            ranked, stages, pair_count = run(method, query)
            synchronize(device)
            latency_ms = (time.perf_counter() - started) * 1000
            ids = [hit["id"] for hit in ranked]
            metrics = ranking_metrics(ids, relevant, top_k)
            samples[method].append((metrics, latency_ms, pair_count))
            detail[method] = ids
            for stage, recalled_ids in stages.items():
                if not set(ids).issubset(recalled_ids):
                    raise RuntimeError("精排结果包含召回范围之外的文档")
                recall_stage[stage].append(len(recalled_ids & relevant) / len(relevant))
        per_query.append(detail)
        if index % 25 == 0 or index == len(queries):
            print(f"已对比 {index}/{len(queries)} 个查询", flush=True)

    summary = {}
    for method, results in samples.items():
        metrics, times, counts = zip(*results)
        summary[method] = {
            **{key: float(np.mean([row[key] for row in metrics])) for key in metrics[0]},
            "latency_ms_p50": float(np.percentile(times, 50)),
            "latency_ms_p95": float(np.percentile(times, 95)),
            "cross_pairs_per_query": float(np.mean(counts)),
            "cross_pairs_total": sum(counts),
        }
    coverage = {key: float(np.mean(values)) for key, values in sorted(recall_stage.items())}
    return summary, coverage, per_query, warmup_count


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bi_ckpt", type=Path, default=CKPT_ROOT / "biencoder_cosine_rerank_best.pt")
    parser.add_argument("--cross_ckpt", type=Path, default=CKPT_ROOT / "crossencoder_rerank_best.pt")
    parser.add_argument("--bert_path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--exclude_queries_from", type=Path, help="排除指定历史评估 JSON 中的查询文本")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--n_queries", type=int, default=100)
    parser.add_argument("--n_candidates", type=int, default=500)
    parser.add_argument("--recall_k", type=int, default=50)
    parser.add_argument("--fusion_k", type=int, help="排名融合的候选深度，通常为 20")
    parser.add_argument("--bm25_k", type=int, help="可选：排名融合前的 BM25 候选数")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--cross_batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.fusion_k is None:
        args.fusion_k = min(max(args.top_k, DEFAULT_FUSION_K), args.recall_k)
    if not 1 <= args.top_k <= args.fusion_k <= args.recall_k <= args.n_candidates:
        parser.error("需要满足 1 <= top_k <= fusion_k <= recall_k <= n_candidates")
    if args.bm25_k is not None and not args.fusion_k <= args.bm25_k <= args.n_candidates:
        parser.error("需要满足 fusion_k <= bm25_k <= n_candidates")
    if args.output is None:
        output_dir = "retrieval_fusion" if args.bm25_k is None else "retrieval_bm25"
        args.output = STUDY_ROOT / output_dir / "original100.json"
    if args.n_queries < 1 or args.cross_batch_size < 1:
        parser.error("n_queries 和 cross_batch_size 必须为正整数")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前 PyTorch 无法使用 CUDA；如需做 CPU 冒烟验证，请显式指定 --device cpu")
    return args


def select_benchmark_rows(prior_path, dataset_sha):
    rows = load_jsonl(DATA_PATH)
    if prior_path is None:
        return rows, 0
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    if prior["settings"]["dataset_sha256"] != dataset_sha:
        raise ValueError("排除查询的文件使用了不同版本的数据集")
    excluded = {row["query"] for row in prior["queries"]}
    return [row for row in rows if row["sentence1"] not in excluded], len(excluded)


def main():
    args = parse_args()
    for path in (args.bi_ckpt, args.cross_ckpt):
        if not path.is_file():
            raise FileNotFoundError(f"缺少微调权重：{path}")
    bert_path = args.bert_path or resolve_model_path()
    if not bert_path.is_dir():
        raise FileNotFoundError(f"缺少本地 BERT 目录：{bert_path}")
    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    dataset_sha = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    rows, excluded_count = select_benchmark_rows(args.exclude_queries_from, dataset_sha)
    documents, relevant = build_benchmark(
        rows, args.n_queries, args.n_candidates, args.seed
    )
    service = RetrievalService(args.bi_ckpt, args.cross_ckpt, bert_path, device, args.cross_batch_size)
    print(f"设备：{device_name}；查询：{len(relevant)}；候选：{len(documents)}", flush=True)
    synchronize(device)
    started = time.perf_counter()
    service.set_documents(documents)
    synchronize(device)
    preencode_ms = (time.perf_counter() - started) * 1000
    bm25_build_ms = None
    if args.bm25_k is not None:
        started = time.perf_counter()
        service.build_bm25_index()
        bm25_build_ms = (time.perf_counter() - started) * 1000
    summary, recall, per_query, warmup_count = evaluate(
        service, relevant, device, args.top_k, args.recall_k, args.fusion_k, args.bm25_k
    )
    result = {
        "settings": {
            "dataset": "AFQMC validation",
            "dataset_sha256": dataset_sha,
            "n_queries": len(relevant),
            "n_candidates": len(documents),
            "recall_k": args.recall_k,
            "fusion_k": args.fusion_k,
            "bm25_k": args.bm25_k,
            "rrf_offset": RRF_OFFSET,
            "rrf_bi_weight": RRF_BI_WEIGHT,
            "top_k": args.top_k,
            "seed": args.seed,
            "excluded_queries": excluded_count,
            "excluded_queries_from": args.exclude_queries_from.name if args.exclude_queries_from else None,
            "cross_batch_size": args.cross_batch_size,
            "warmup_queries": warmup_count,
            "device": str(device),
            "device_name": device_name,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "bi_checkpoint": args.bi_ckpt.name,
            "cross_checkpoint": args.cross_ckpt.name,
        },
        "document_preencode_ms": preencode_ms,
        "bm25_index_build_ms": bm25_build_ms,
        "recall_stage": recall,
        "methods": summary,
        "documents": documents,
        "queries": per_query,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"结果已保存：{args.output}")


if __name__ == "__main__":
    main()
