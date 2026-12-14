"""固定公告样本的词面检索与文本比较。"""

import json
import math
from collections import Counter
from pathlib import Path

from agent_app.tool_result import success as _ok

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parents[1] / "week07" / "code" / "data" / "processed"
_library = None


def _tokenize(text):
    chars = list(text)
    return chars + [text[i:i + 2] for i in range(len(text) - 1)]


def _get_library():
    global _library
    if _library is not None:
        return _library
    path = DATA / "dev_extract.jsonl"
    by_type = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            row = json.loads(line)
            text = row.get("text", "")
            event = row.get("event") or row.get("events") or {}
            typ = event.get("type") if isinstance(event, dict) else None
            if not typ or not text or len(text) > 240:
                continue
            bucket = by_type.setdefault(typ, [])
            if len(bucket) < 4:
                bucket.append({"id": f"dev-{line_no}", "text": text, "type": typ})
    _library = [row for rows in by_type.values() for row in rows]
    return _library


def search_similar_events(query: str, k: int = 3):
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        raise ValueError("query 必须为 1～1000 字")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 5:
        raise ValueError("k 必须为 1～5 的整数")
    library = _get_library()
    if not library:
        return {"ok": False, "error_type": "empty", "content": "本地历史公告库为空"}
    docs = [_tokenize(row["text"]) for row in library]
    df = Counter(term for doc in docs for term in set(doc))
    avgdl = sum(map(len, docs)) / len(docs)
    query_terms = set(_tokenize(query))
    scored = []
    for row, tokens in zip(library, docs):
        tf = Counter(tokens)
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq:
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * freq * 2.5 / (freq + 1.5 * (0.25 + 0.75 * len(tokens) / avgdl))
        scored.append((score, row))
    hits = [{"id": row["id"], "text": row["text"], "type": row["type"], "bm25_score": round(score, 4)}
            for score, row in sorted(scored, key=lambda item: item[0], reverse=True)[:k] if score > 0]
    return _ok({"hits": hits, "method": "字符 BM25 词面检索，非语义模型；相似不代表同一事件"},
               "week07/code/data/processed/dev_extract.jsonl；week08/code/baseline/bm25.py 的算法")


def compare_texts(a: str, b: str):
    if not all(isinstance(x, str) and x.strip() and len(x) <= 1000 for x in (a, b)):
        raise ValueError("a、b 均须为 1～1000 字")
    sa, sb = set(_tokenize(a)), set(_tokenize(b))
    score = len(sa & sb) / len(sa | sb)
    return _ok({"lexical_similarity": round(score, 4), "method": "字符与双字 Jaccard",
                "note": "只衡量词面重叠，不判断事件是否相同；没有适用于本领域的已校准阈值"},
               "week08/code/baseline/edit_distance.py 的字符相似度思路")


