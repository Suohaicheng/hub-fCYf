"""延迟基准：路由 × 20 条 query，报 P50/P95（用于报告与后台）。"""
import json, statistics, time, urllib.request

BASE = "http://127.0.0.1:8008"
QS = ["花呗怎么提额", "借呗还款日", "花呗逾期利息", "怎么开通花呗", "借呗额度提升",
      "花呗能交电费吗", "借呗提前还款", "花呗分期手续费", "花呗被冻结", "借呗上征信吗",
      "花呗还款日期修改", "支付宝怎么关闭花呗", "借呗利息多少", "花呗怎么用", "网商贷和借呗",
      "花呗临时额度", "借呗还清后额度", "花呗退款到哪", "花呗人脸识别", "借呗借款到账时间"]

def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))

def bench(name, ov):
    lat = []
    for q in QS:
        t0 = time.perf_counter()
        post("/search", {"query": q, "overrides": ov})
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    p50 = statistics.median(lat); p95 = lat[int(len(lat) * 0.95) - 1]
    print(f"{name:14s} n={len(lat)} P50={p50:.0f} ms  P95={p95:.0f} ms  min={lat[0]:.0f} max={lat[-1]:.0f}")
    return {"name": name, "p50": round(p50, 1), "p95": round(p95, 1), "min": round(lat[0], 1), "max": round(lat[-1], 1)}

def main():
    base = {"routes": {"bm25": False, "tfidf": False, "bi4": False, "bi12": False, "qwen3": False}, "fusion": "cascade"}
    out = []
    for name, r, rerank in (("bm25", {"bm25": True}, False), ("tfidf", {"tfidf": True}, False),
                            ("bi4", {"bi4": True}, False), ("bi12", {"bi12": True}, False),
                            ("qwen3", {"qwen3": True}, False),
                            ("multi-rrf", {"bm25": True, "bi4": True, "qwen3": True}, False),
                            ("multi-rrf+ce", {"bm25": True, "bi4": True, "qwen3": True}, True)):
        ov = {"routes": {**base["routes"], **r}, "fusion": "rrf" if "multi" in name else "cascade",
              "rerank": rerank}
        out.append(bench(name, ov))
    with open("search/bench_latency.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
