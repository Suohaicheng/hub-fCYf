"""对搜索服务做真实调用测试 + 延迟基准（服务已在 8008 端口跑起来时使用）。"""
import json, sys, time
import urllib.request

BASE = "http://127.0.0.1:8008"

def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))

CASES = [
    ("花呗怎么提额", "in-domain"),
    ("蚂蚁借呗逾期了会怎么样", "in-domain"),
    ("花呗分期可以提前还款吗", "in-domain"),
    ("今天天气怎么样", "out-of-domain"),
    ("帮我写一段 python 快排", "out-of-domain"),
    ("asdfghjklqwer", "nonsense"),
]

def main():
    print("== 配置 ==")
    cfg = get("/admin/config")
    print(json.dumps({k: cfg[k] for k in ("routes", "fusion", "high", "low", "rerank")}, ensure_ascii=False))
    print("\n== 单条查询 ==")
    for q, tag in CASES:
        t0 = time.perf_counter()
        d = post("/search", {"query": q})
        ms = (time.perf_counter() - t0) * 1000
        top = d["results"][0] if d["results"] else None
        print(f"[{tag:13s}] {q!r} -> {d['decision']:8s} top1={top['score'] if top else None}"
              f" {('| ' + top['text'][:24]) if top else ''} | {ms:.0f} ms | {d['message'][:40]}")
    print("\n== 路由对比（同一 query）==")
    q = "花呗怎么提额"
    combos = {
        "bm25 only": {"routes": {"bm25": True, "tfidf": False, "bi4": False, "bi12": False, "qwen3": False}, "fusion": "cascade"},
        "bi4 only": {"routes": {"bm25": False, "tfidf": False, "bi4": True, "bi12": False, "qwen3": False}, "fusion": "cascade"},
        "qwen3 only": {"routes": {"bm25": False, "tfidf": False, "bi4": False, "bi12": False, "qwen3": True}, "fusion": "cascade"},
        "bi12 only": {"routes": {"bm25": False, "tfidf": False, "bi4": False, "bi12": True, "qwen3": False}, "fusion": "cascade"},
        "multi+rrf": {"routes": {"bm25": True, "tfidf": False, "bi4": True, "bi12": False, "qwen3": True}, "fusion": "rrf"},
    }
    for name, ov in combos.items():
        d = post("/search", {"query": q, "overrides": ov})
        top = d["results"][0] if d["results"] else None
        print(f"{name:12s} {d['latency_ms']['total']:7.1f} ms  top1={top['score'] if top else None} "
              f"{('| ' + top['text'][:20]) if top else ''}  {d['decision']}")
    print("\n== 统计 ==")
    print(json.dumps(get("/stats"), ensure_ascii=False)[:400])

if __name__ == "__main__":
    main()
