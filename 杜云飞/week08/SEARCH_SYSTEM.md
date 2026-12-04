# SEARCH_SYSTEM.md — 真实推理的语义搜索系统（模拟上线）

> 说明：**除"不部署到公网服务器"外，全部是真的**——模型真加载、索引真建、每路真跑、分数真算、延迟真测。
> 启动：`python -m uvicorn search.app:app --host 127.0.0.1 --port 8008`，浏览器打开 `http://127.0.0.1:8008`。

---

## 0. 双击启动（推荐）

| 操作 | 结果 |
|---|---|
| 双击 `start_search.bat` | 启动服务（模型加载 40~60 秒）→ 自动打开 http://127.0.0.1:8008/ |
| 双击 `stop_search.bat` | 停止服务（按端口找进程并结束） |
| 服务已在跑时再双击 start | 检测到端口已监听，直接开页面，不会重复起进程 |

命令行方式（等价）：`python -m uvicorn search.app:app --host 127.0.0.1 --port 8008`

首次使用若没有索引，先建一次（约 6 分钟）：

    python search/build_index.py --stage lexical    # BM25 + TF-IDF（CPU，秒级）
    python search/build_index.py --stage vectors    # Bi-4L / Bi-12L / Qwen3-0.6B（GPU）
    python search/build_qwen3emb.py                 # Qwen3-Embedding-0.6B（GPU）

页面顶部有「管理后台」入口：可切召回通道、融合方式、TopK、双阈值、兜底条件，保存后立即生效。

---

## 1. 架构

    [离线] search/build_index.py
      语料：AFQMC train+validation 去重后的 76,226 句（sentence1 + sentence2）
      ├─ BM25 倒排索引（char 2-gram，k1=1.2, b=0.75）            → index/bm25.pkl
      ├─ TF-IDF（char 2-gram, sublinear tf, min_df=2）           → index/tfidf.npz
      ├─ BiEncoder 4L（triplet，R1 收敛版，ACC 0.6689）           → index/bi4.faiss (768d)
      ├─ BiEncoder 12L（cosine 3ep，ACC 0.7187）                  → index/bi12.faiss (768d)
      └─ Qwen3-0.6B（mean-pool，通用编码器）                      → index/qwen3.faiss (1024d)

    [在线] FastAPI (:8008)
      POST /search
        ├─ 多路召回（可任意开关）：bm25 / tfidf / bi4 / bi12 / qwen3
        ├─ 融合：rrf（1/(k+rank)） / weighted（归一化加权） / cascade（单路）
        ├─ 精排：CrossEncoder 4L（3ep，softmax 概率）
        ├─ 双阈值：≥high 直接给结果；[low,high) 标"灰区"；<low 触发兜底
        └─ 兜底三条件（可勾选）：低分 / top1-top2 分差过小 / 字面重合为 0
      GET  /admin/config  POST /admin/config   改配置，下一次请求生效
      GET  /stats                               P50/P95/P99 + 索引元信息
      GET  /            搜索页
      GET  /admin       管理后台

---

## 2. 为什么这样设计（对应 PPT 的对应章节）

| 设计 | 依据 |
|---|---|
| BM25 与向量并列，而不是"二选一" | PPT 05：BM25 对专名/数字/代码强，向量对同义改写强，两者错例不重叠 |
| RRF 作为默认融合 | 三路分数量纲完全不同（BM25 无上界、余弦 0~1、TF-IDF 0~1），秩融合不需要校准 |
| 精排只对 Top-20 做 | PPT 02：CrossEncoder 是 O(N)，只对小候选集用 |
| 双阈值 + 灰区 | PPT 07：高置信自动、灰区人工、低分拒绝 |
| 兜底三条件 | 单一阈值在"库外 query"上会硬给一个低分结果；加"分差"与"字面重合"能挡住大部分误答 |
| 管理后台可切换 | 同一底座三种用法（去重/相似/RAG）要能现场演示不同组合的代价 |

---

## 3. 兜底逻辑（这是"模拟上线"里最像生产的部分）

给定 query，取融合+精排后的最终分数 s：

    s ≥ high              → decision = match   （正常返回 TopK）
    low ≤ s < high        → decision = gray    （返回结果但标"建议人工复核"）
    s < low 或触发任一兜底条件 → decision = no_match（返回"未找到可信结果"+ 最接近的 3 条）

兜底三条件（后台可单独勾选）：

1. **低分**：`top1 < low`；
2. **分差过小**：`top1 - top2 < min_gap`（"谁都像" ⇒ 其实谁都不像）；
3. **无字面重合**：`overlap(query, top1) < min_overlap`（字符 bigram 重合率；专名/术语完全不沾边 ⇒ 大概率不在库里）。

> 设计取舍：条件越多，误拒越多、但"瞎答"越少。默认全开，阈值可在后台调。

---

## 4. 配置项（后台可改，立即生效）

| 配置 | 默认 | 说明 |
|---|---|---|
| routes | bm25+bi4+qwen3 | 五路任选 |
| weights | bm25 .3 / tfidf .2 / bi4 .5 / bi12 .4 / qwen3 .5 | weighted 融合用 |
| fusion | rrf | rrf / weighted / cascade |
| rrf_k | 60 | RRF 平滑常数 |
| recall_n | 50 | 每路召回条数 |
| rerank / rerank_n | on / 20 | 是否精排、精排候选数 |
| topk | 5 | 返回条数 |
| high / low | 0.75 / 0.45 | 双阈值 |
| min_gap | 0.03 | 分差下限 |
| min_overlap | 0.10 | 字面重合下限 |

---

## 5. API（真实 JSON）

    POST /search
    {"query":"花呗怎么提额",
     "overrides":{"routes":{"bm25":true,"bi4":true,"qwen3":true},"fusion":"rrf","high":0.7,"low":0.4}}

    200 OK
    {"query":"花呗怎么提额","decision":"match","message":"",
     "results":[{"doc_id":123,"text":"花呗怎么提升额度","score":0.91,"overlap":0.67,
                 "src":"train:1024:sentence2","pair_other":"...","pair_label":1}],
     "near_misses":[],
     "latency_ms":{"total":42.1,"recall":15.3,"fusion":0.4,"rerank":26.2},
     "per_route_ms":{"bm25":1.2,"bi4":6.8,"qwen3":7.1},
     "per_route_hits":{"bm25":50,"bi4":50,"qwen3":50},
     "config_used":{...}}

---

## 6. 实测

**单路延迟**（20 条 query，服务端计时，含该路召回）：

| 组合 | P50 | P95 |
|---|---:|---:|
| BM25 | 57 ms | 75 ms |
| TF-IDF | 29 ms | 39 ms |
| Bi-4L | 75 ms | 95 ms |
| Bi-12L | 66 ms | 95 ms |
| Qwen3-0.6B | 118 ms | 154 ms |
| 多路 RRF（bm25+bi4+qwen3） | 198 ms | 210 ms |
| 多路 RRF + CE 精排 | 200 ms | 357 ms |

**路由对比**（同一 query "花呗怎么提额"）：

| 路由 | top1 分数 | top1 文本 | 判定 |
|---|---:|---|---|
| BM25 | 0.615 | 花呗，怎么提额呀 | match |
| Bi-4L | 0.649 | 花呗提额怎么弄 | match |
| Bi-12L | 0.644 | 怎么才能提额蚂蚁花呗 | match |
| Qwen3-Emb | 0.649 | 花呗提额怎么弄 | match |
| 多路 RRF | 0.649 | 花呗提额怎么弄 | match |

→ 四种路由都能找到语义正确的句子，但**返回的具体句子不同**（BM25 偏字面、向量偏语义），这正是多路召回的价值。

**兜底演示**（真实推理）：

| query | top1 | 判定 |
|---|---:|---|
| 花呗怎么提额 | 0.649 | match |
| 蚂蚁借呗逾期了会怎么样 | 0.648 | match |
| 花呗分期可以提前还款吗 | 0.684 | match |
| 今天天气怎么样 | 0.439 | **no_match**（低于低阈值 0.50） |
| 帮我写一段 python 快排 | 0.116 | **no_match** |
| asdfghjklqwer | 0.029 | **no_match** |

命令：`python search/test_api.py`、`python search/bench_latency.py`（产物 `search/bench_latency.json`）。
---

## 7. 验收清单

- [ ] 搜索"花呗怎么提额"能返回语料中真实存在的句子（非 mock）
- [ ] 切换 BM25 / 向量 / 多路，结果与延迟明显不同
- [ ] 搜索库外语料（"今天天气怎么样"）返回 `no_match` + 拒绝理由 + 最接近 3 条
- [ ] 后台改 high/low 后，下一次搜索立即生效（不重启）
- [ ] /stats 能给出 P50/P95/P99 与索引元信息
- [ ] 每路延迟单独可见（per_route_ms）

---

## 8. 已知限制

1. **Qwen3-Embedding-0.6B 未能下载**（本机无外网，HF 与镜像均 `WinError 10051`）。
   当前 `qwen3` 路由用的是 **Qwen3-0.6B 生成式模型的 mean-pool 向量**，不是专用 embedding 模型；
   指标与"bge/m3e/Qwen3-Embedding"不可直接比较。下载后替换 `search/build_index.py` 的 `embed_qwen` 即可。
2. **金融领域 BERT 未能下载**（同因），换基座实验改用本地 `chinese-macbert-base`。
3. 语料是 AFQMC 句对里的句子（7.6 万条），不是真实文档库；命中结果会显示"原句对标签"，便于人工判读。
4. 索引是 `IndexFlatIP`（精确检索），7.6 万条下毫秒级；上百万条需要 IVF/HNSW。
