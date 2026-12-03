"""复用周八模型的内存检索与精排。"""

import heapq
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import torch
from transformers import BertTokenizerFast

CODE_ROOT = Path(__file__).resolve().parents[1] / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from baseline.bm25 import BM25, tokenize
from common.model import build_crossencoder
from service.match_service import MatchService

DEFAULT_FUSION_K = 20
DEFAULT_BM25_K = 100
RRF_OFFSET = 10
RRF_BI_WEIGHT = 0.5


def fuse_rankings(recalled, reranked, k):
    """用倒数名次融合（RRF）合并同一批候选的两份排序。"""
    cross_positions = {hit["id"]: rank for rank, hit in enumerate(reranked, start=1)}
    fused = []
    for bi_rank, hit in enumerate(recalled, start=1):
        doc_id = hit["id"]
        cross_rank = cross_positions[doc_id]
        score = RRF_BI_WEIGHT / (RRF_OFFSET + bi_rank) + (1 - RRF_BI_WEIGHT) / (RRF_OFFSET + cross_rank)
        fused.append({"id": doc_id, "score": score, "bi_rank": bi_rank, "cross_rank": cross_rank})
    fused.sort(key=lambda hit: (-hit["score"], hit["bi_rank"]))
    return [{**hit, "rank": rank} for rank, hit in enumerate(fused[:k], start=1)]


class BM25Index:
    """用候选库统计 IDF，再缓存每个词对各文档的分数贡献。"""

    def __init__(self, documents):
        corpus = [tokenize(doc["text"]) for doc in documents]
        model = BM25(corpus)
        self.size = len(corpus)
        self.postings = defaultdict(list)
        for index, tokens in enumerate(corpus):
            norm = model.k1 * (1 - model.b + model.b * len(tokens) / (model.avgdl or 1.0))
            for term, count in Counter(tokens).items():
                score = model.idf[term] * (count * (model.k1 + 1)) / (count + norm)
                self.postings[term].append((index, score))

    def search(self, query, k):
        if k < 1:
            raise ValueError("k 必须为正整数")
        limit = min(k, self.size)
        scores = defaultdict(float)
        for term in sorted(set(tokenize(query))):
            for index, score in self.postings.get(term, ()):
                scores[index] += score
        ranked = heapq.nsmallest(limit, scores, key=lambda index: (-scores[index], index))
        if len(ranked) < limit:
            unmatched = (index for index in range(self.size) if index not in scores)
            ranked.extend(islice(unmatched, limit - len(ranked)))
        return ranked


class SubsetMatchService(MatchService):
    """复用文档向量缓存，但只计算给定候选位置的余弦分数。"""

    def search_subset(self, query, positions, k):
        if not positions:
            return []
        query_embedding = self._encode([query])[0]
        indices = torch.tensor(positions, dtype=torch.long, device=query_embedding.device)
        scores = (self._doc_embs.index_select(0, indices) @ query_embedding).tolist()
        ranked = sorted(zip(positions, scores), key=lambda item: (-item[1], item[0]))
        return [
            {"id": self._docs[index]["id"], "score": round(score, 4), "rank": rank}
            for rank, (index, score) in enumerate(ranked[:k], start=1)
        ]


class CrossEncoderRanker:
    """对查询和候选逐对打分，按正类与负类 logit 的差值排序。"""

    def __init__(self, ckpt_path, bert_path, device, batch_size=64):
        if batch_size < 1:
            raise ValueError("batch_size 必须为正整数")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        saved = checkpoint.get("args", {})
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.max_length = int(saved.get("max_length", 128))
        self.tokenizer = BertTokenizerFast.from_pretrained(str(bert_path), local_files_only=True)
        self.model = build_crossencoder(
            bert_path=str(bert_path), num_hidden_layers=saved.get("num_hidden_layers")
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def rank(self, query, documents, k=5):
        if k < 1:
            raise ValueError("k 必须为正整数")
        scored = []
        for start in range(0, len(documents), self.batch_size):
            batch = documents[start : start + self.batch_size]
            inputs = self.tokenizer(
                [query] * len(batch),
                [doc["text"] for doc in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**inputs)
            margins = (logits[:, 1] - logits[:, 0]).tolist()
            scored.extend((doc["id"], score) for doc, score in zip(batch, margins))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [
            {"id": doc_id, "score": score, "rank": rank}
            for rank, (doc_id, score) in enumerate(scored[:k], start=1)
        ]


class RetrievalService:
    """同一个文档库支持双编码器、交叉编码器和两阶段检索。"""

    def __init__(self, bi_ckpt, cross_ckpt, bert_path, device, batch_size=64):
        self.retriever = SubsetMatchService(
            ckpt_path=bi_ckpt, bert_path=bert_path, device=device, use_faiss=False
        )
        if self.retriever.degraded:
            raise RuntimeError(f"BiEncoder 无法加载：{self.retriever.degrade_reason}")
        self.ranker = CrossEncoderRanker(cross_ckpt, bert_path, device, batch_size)
        self.documents = []
        self.documents_by_id = {}
        self._bm25_index = None

    def set_documents(self, documents):
        normalized = [{"id": str(doc["id"]), "text": str(doc["text"])} for doc in documents]
        lookup = {doc["id"]: doc for doc in normalized}
        if len(lookup) != len(normalized):
            raise ValueError("文档 ID 必须唯一")
        self.retriever.set_documents(normalized)
        self.documents = normalized
        self.documents_by_id = lookup
        self._bm25_index = None

    def build_bm25_index(self):
        self._bm25_index = BM25Index(self.documents)

    def search(self, query, k=5):
        if k < 1:
            raise ValueError("k 必须为正整数")
        return self.retriever.search(query, k=k)

    def search_cross(self, query, k=5):
        return self.ranker.rank(query, self.documents, k=k)

    def rerank(self, query, hits, k=5):
        candidates = [self.documents_by_id[hit["id"]] for hit in hits]
        return self.ranker.rank(query, candidates, k=k)

    def rerank_fused(self, query, hits, k=5):
        if k < 1:
            raise ValueError("k 必须为正整数")
        if not hits:
            return []
        reranked = self.rerank(query, hits, k=len(hits))
        return fuse_rankings(hits, reranked, k=k)

    def search_reranked(self, query, k=5, recall_k=DEFAULT_FUSION_K):
        """召回后做等权名次融合；score 是融合分，不是相似度或概率。"""
        if not 1 <= k <= recall_k:
            raise ValueError("需要满足 1 <= k <= recall_k")
        return self.rerank_fused(query, self.search(query, k=recall_k), k=k)

    def retrieve_bm25_then_bi(self, query, bm25_k=DEFAULT_BM25_K, recall_k=DEFAULT_FUSION_K):
        if not 1 <= recall_k <= bm25_k:
            raise ValueError("需要满足 1 <= recall_k <= bm25_k")
        if self._bm25_index is None:
            self.build_bm25_index()
        positions = self._bm25_index.search(query, k=bm25_k)
        return [self.documents[index]["id"] for index in positions], self.retriever.search_subset(
            query, positions, k=recall_k
        )

    def search_bm25_reranked(self, query, k=5, bm25_k=DEFAULT_BM25_K, recall_k=DEFAULT_FUSION_K):
        """先按 BM25 筛候选，再在候选中做 BiEncoder 排序和 RRF。"""
        if not 1 <= k <= recall_k <= bm25_k:
            raise ValueError("需要满足 1 <= k <= recall_k <= bm25_k")
        _, recalled = self.retrieve_bm25_then_bi(query, bm25_k=bm25_k, recall_k=recall_k)
        return self.rerank_fused(query, recalled, k=k)
