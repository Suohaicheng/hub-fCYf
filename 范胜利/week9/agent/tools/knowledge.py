# -*- coding: utf-8 -*-
"""本地知识库检索：纯标准库 BM25，不依赖向量库或外部服务。"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

from .base import Tool, ToolResult, ToolSpec

DEFAULT_DOCS = Path(__file__).resolve().parents[1] / "knowledge" / "docs.jsonl"


class KnowledgeTool(Tool):
    def __init__(self, docs_path: str | Path = DEFAULT_DOCS):
        self.docs_path = Path(docs_path)
        self._docs: List[dict] = []
        self._tokens: List[List[str]] = []
        self._df: Counter = Counter()
        self._avg_len: float = 0.0
        self._load()

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="knowledge_search",
            description=(
                "在项目内置的中文知识库中检索资料，返回带编号的标题、片段与相关度。"
                "适合“是什么/介绍/原理/区别/项目背景”等需要依据的问题。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问题或关键词"},
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数，1~5，默认 3",
                        "default": 3,
                        "minimum": 1,
                        "maximum": 5,
                    },
                },
                "required": ["query"],
            },
            returns="命中文档列表（标题、片段、BM25 分数）",
        )

    def _load(self) -> None:
        if not self.docs_path.is_file():
            return
        with self.docs_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                doc = json.loads(line)
                if "id" not in doc or "text" not in doc:
                    continue
                doc.setdefault("title", doc["id"])
                self._docs.append(doc)
                tokens = _tokenize(f"{doc['title']} {doc.get('tags', '')} {doc['text']}")
                self._tokens.append(tokens)
                for term in set(tokens):
                    self._df[term] += 1
        self._avg_len = sum(len(t) for t in self._tokens) / max(1, len(self._tokens))

    def _run(self, query: str, top_k: int = 3) -> ToolResult:
        query = str(query or "").strip()
        if not query:
            return ToolResult(ok=False, content="", error="检索词为空")
        if not self._docs:
            return ToolResult(ok=False, content="", error="知识库为空或文件缺失")
        top_k = max(1, min(int(top_k or 3), 5))
        q_tokens = _tokenize(query)
        if not q_tokens:
            return ToolResult(ok=False, content="", error="检索词没有有效字符")

        scores = [self._score(q_tokens, idx) for idx in range(len(self._docs))]
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        top_score = max((scores[idx] for idx in order), default=0.0)
        cutoff = max(top_score * 0.22, 0.55)
        hits = []
        for rank, idx in enumerate(order, 1):
            if scores[idx] <= 0 or scores[idx] < cutoff:
                continue
            doc = self._docs[idx]
            hits.append({
                "ref": f"K{rank}",
                "id": doc["id"],
                "title": doc["title"],
                "score": round(scores[idx], 3),
                "snippet": _snippet(doc["text"], q_tokens),
            })

        if not hits:
            return ToolResult(
                ok=True,
                content="知识库中没有找到直接相关的资料。",
                data={"query": query, "hits": [], "matched": False},
            )

        lines = [f"检索到 {len(hits)} 条相关资料："]
        for hit in hits:
            lines.append(f"[{hit['ref']}]《{hit['title']}》（score={hit['score']}）：{hit['snippet']}")
        return ToolResult(
            ok=True,
            content="\n".join(lines),
            data={"query": query, "hits": hits, "matched": True},
        )

    def _score(self, q_tokens: List[str], idx: int) -> float:
        tokens = self._tokens[idx]
        counts = Counter(tokens)
        doc_len = len(tokens)
        n_docs = len(self._docs)
        k1, b = 1.5, 0.75
        score = 0.0
        for term in set(q_tokens):
            tf = counts.get(term, 0)
            if not tf:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            denominator = tf + k1 * (1 - b + b * doc_len / max(self._avg_len, 1e-9))
            score += idf * tf * (k1 + 1) / denominator
        # 标题命中给一点额外权重，避免正文长文档淹没短标题
        title_tokens = set(_tokenize(self._docs[idx]["title"]))
        score += 1.2 * len(title_tokens & set(q_tokens))
        return score


_STOP_BIGRAMS = {
    "什么", "么是", "一下", "这个", "那个", "我们", "他们", "可以", "以及",
    "因为", "所以", "但是", "如果", "就是", "不是", "已经", "进行", "通过",
    "其中", "相关", "内容", "问题", "回答", "怎么", "如何", "哪个", "哪些",
}


def _tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    tokens: List[str] = []
    for chunk in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
        if chunk[0].isascii():
            tokens.append(chunk)
        elif len(chunk) == 1:
            tokens.append(chunk)
        else:
            # 只保留 bigram：单字（“的/是/一”）会把所有文档都打成相关。
            tokens.extend(
                gram for gram in (chunk[i:i + 2] for i in range(len(chunk) - 1))
                if gram not in _STOP_BIGRAMS
            )
    return tokens


def _snippet(text: str, q_tokens: List[str], limit: int = 150) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    positions = [text.find(tok) for tok in q_tokens if len(tok) == 2 and tok in text]
    positions = [p for p in positions if p >= 0]
    start = max(0, (min(positions) if positions else 0) - 30)
    return ("…" if start else "") + text[start:start + limit].strip() + "…"
