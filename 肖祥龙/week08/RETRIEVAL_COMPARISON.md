# 中文语义检索中的召回与精排对比

本实验比较 BiEncoder 单独检索、CrossEncoder 全库打分、Top-50 纯精排，以及 **Top-20 排名融合**。四路都返回前 5 条，不依赖向量数据库或 FAISS。重新评估后，排名融合比只用 BiEncoder 在两组查询的 `Recall@5` 上都高 **6 个百分点**。

## 原始三种方案

| 方案 | 查询时怎么做 | 每个查询的 CrossEncoder 打分对数 |
| --- | --- | ---: |
| 只用 BiEncoder | 文档向量预先缓存在内存中；查询编码一次，与 500 条文档向量做点积，按余弦分数取前 5 | 0 |
| 只用 CrossEncoder | 查询分别与 500 条候选配对，批量打分并取前 5 | 500 |
| BiEncoder → CrossEncoder | 先对 500 条候选做向量召回，取前 50；再给这 50 对打分并取前 5 | 50 |

两条使用 CrossEncoder 的路线共用同一个模型，按正类与负类的 logit 差值排序，不用分类阈值。精排只能改变候选顺序，不能找回召回前 50 中没有的文档。

## 数据与指标

- 从 AFQMC 验证集固定抽取 100 个至少有一条已知同义句的查询，种子为 42。将它们的已知正例放入共享题库，再从去重后的验证集候选中随机补足 500 条。三路使用同一查询和完全相同的候选库。
- `Recall@5` 衡量找回多少已知正例；`MRR@5` 关注首个已知正例出现得有多早；`nDCG@5` 给排位靠前的已知正例更高权重。额外记录 `Recall@50`，用来区分召回漏掉和精排没排进前 5。
- 查询延迟包含分词、模型计算、排序和 GPU 同步，不包含模型加载或文档预编码。每路先预热 5 个查询，再以单查询为单位计时；表中的 P50、P95 分别是延迟中位数和第 95 百分位。
- AFQMC 原本是句对分类数据，随机补入的候选不等于人工确认的负例。验证集也参与了训练时的模型选点，且检索题库特意保留了已知正例。因此结果用于三路受控对比，不代表独立测试或线上检索表现。

## 原始 GPU 实测结果

设备：RTX 4070 Ti，PyTorch 2.6.0+cu126，Transformers 4.55.0。BiEncoder 和 CrossEncoder 均训练 3 轮，按验证集加权 F1 分别选用第 3 轮和第 2 轮的权重。CrossEncoder 推理批大小为 64。

| 方案 | Recall@5 | MRR@5 | nDCG@5 | P50（毫秒） | P95（毫秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 只用 BiEncoder | **71%** | **0.5050** | **0.5563** | **2.63** | **2.88** |
| 只用 CrossEncoder | 62% | 0.4348 | 0.4813 | 111.32 | 135.05 |
| BiEncoder → CrossEncoder | 67% | 0.4525 | 0.5066 | 11.80 | 18.87 |

500 条文档的一次性向量编码耗时 **290.50 毫秒**。两阶段的召回前 50 覆盖了 99 个查询的已知正例；其中 67 个最后进入前 5，32 个已召回但没排进前 5，另有 1 个在召回阶段就漏掉。

**在原始三路中，优先选只用 BiEncoder。** 它在三种排序指标上都最好，且查询延迟最低。两阶段相比全库 CrossEncoder 提高了 5 个百分点的 `Recall@5`，中位延迟约为其 1/9.4；但相比只用 BiEncoder，精排让 11 个查询新命中，也让 15 个原本命中的查询掉出前 5，净少 4 个。

| 查询 | 数据标注的同义句 | 只用 BiEncoder | 两阶段 |
| --- | --- | ---: | ---: |
| 借呗什么时候，还款 | 借呗是多久还款 | 未进前 5 | 第 3 |
| 刚在借呗借了钱，现在不想借了，但还没到银行卡里，怎样 | 借呗借钱不到账，现在可以取消吗 | 第 5 | 未进前 5 |

如果要继续试精排，优先检查这 32 个「已召回但没排进前 5」的查询，以及排在它们前面的候选是否真的不相关。当前 `Recall@50` 已达 99%，扩大召回范围并不能直接解决这类排序问题。

## Top-20 排名融合复测

同一批前 20 条候选保留 BiEncoder 名次，再由 CrossEncoder 给出另一份排序。用倒数名次融合（RRF）分数 `0.5 / (10 + Bi 名次) + 0.5 / (10 + Cross 名次)` 从高到低取前 5，名次从 1 开始；融合分相同时保留 BiEncoder 的先后顺序。这是排名分数，不是相似度或概率。两个模型沿用原权重，不重训。

| 查询组 | 方案 | Recall@5 | MRR@5 | nDCG@5 | P50（毫秒） | P95（毫秒） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 原 100 条 | 只用 BiEncoder | 71% | 0.5050 | 0.5563 | **2.31** | **2.78** |
| 原 100 条 | CrossEncoder 全库打分 | 62% | 0.4348 | 0.4813 | 108.86 | 133.50 |
| 原 100 条 | Top-50 纯精排 | 67% | 0.4525 | 0.5066 | 11.69 | 18.48 |
| 原 100 条 | **Top-20 排名融合** | **77%** | **0.5572** | **0.6100** | 6.66 | 9.38 |
| 另 200 条 | 只用 BiEncoder | 80% | 0.5395 | 0.6047 | **2.27** | **2.86** |
| 另 200 条 | CrossEncoder 全库打分 | 77.5% | 0.5363 | 0.5960 | 107.59 | 135.47 |
| 另 200 条 | Top-50 纯精排 | 80.5% | 0.5548 | 0.6176 | 11.78 | 21.98 |
| 另 200 条 | **Top-20 排名融合** | **86%** | **0.5992** | **0.6644** | 6.58 | 9.36 |

两组各有 500 条共享候选。原 100 条和原始题库完全相同，用于选参数；另外 200 条排除了原查询文本，用种子 43 重建题库，没有用于选参数。另 200 条中，融合相比 BiEncoder 让 15 个查询新进前五、3 个掉出前五。相比 Top-50 纯精排，CrossEncoder 每次打分从 50 对降到 20 对，实测 P95 从 **21.98 毫秒降到 9.36 毫秒**；但仍慢于只用 BiEncoder。

取舍：如果目标是前五命中和排序质量、且延迟允许，优先用排名融合；如果更介意延迟，保留只用 BiEncoder。另 200 条仍来自同一个 AFQMC 验证集，不是独立测试。Top-20 候选的 `Recall@20` 为 95%，融合仍无法找回其范围外的正例。

## BM25 前置筛选复测

在排名融合前加一层词面召回：`500 条 → BM25 取 100 条 → BiEncoder 取 20 条 → CrossEncoder 和 BiEncoder 名次融合取前 5`。BM25 用单字和相邻双字，按候选库文本建倒排索引，不用查询标签。BM25 分数只用于筛选，不参与最终融合。BiEncoder 在查询时只对这 100 条候选做点积；两条融合路线都只给 20 对做 CrossEncoder 打分。

| 查询组 | 方案 | Recall@5 | MRR@5 | nDCG@5 | P50（毫秒） | P95（毫秒） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 原 100 条 | 不加 BM25 | 77% | 0.5572 | 0.6100 | 6.48 | 9.59 |
| 原 100 条 | BM25 Top-100 前置 | 79% | 0.5737 | 0.6271 | 7.07 | 9.87 |
| 另 200 条 | 不加 BM25 | 86% | 0.5992 | 0.6644 | 6.57 | 9.92 |
| 另 200 条 | BM25 Top-100 前置 | 85% | 0.5983 | 0.6614 | 7.08 | 10.71 |

另 200 条中，BM25 前 100 覆盖 **98.5%** 的已知正例。经 BiEncoder 取前 20 后，覆盖率反而从直召的 95% 升到 97%，但最后进前五的查询少了 2 个（1 个新进、3 个掉出），说明候选覆盖增加并不保证最终排序改善。也有正例在第一层被截断，例如「花呗还款是否还完了」对应的「我花呗已经还清了吗」。

**当前 500 条题库不建议默认加 BM25 硬筛。** 原 100 条提升没有在另 200 条上复现，P95 还增加了 0.79 毫秒。在这个规模下，减少 BiEncoder 的点积数量不足以抵消额外的 BM25 查询和候选提取开销。若扩大题库后要引入 BM25，可以再对比词面和语义并行召回、取并集的做法。

## 复现实验

从仓库根目录运行，使用已通过 CUDA 运算检查的 Python。已有同配置的权重时，跳过训练命令。BERT 底座读取 `week08/pretrain_models/bert-base-chinese` 中的本地文件。

```powershell
$env:TORCH_ALLOW_TF32_CUBLAS_OVERRIDE = '1'
python -B week08/code/biencoder/train.py --loss cosine --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 --tag rerank
python -B week08/code/crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 --tag rerank
Remove-Item Env:TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
python -B week08/study/compare_retrieval.py --device cuda
python -B week08/study/compare_retrieval.py --device cuda --n_queries 200 --seed 43 --exclude_queries_from week08/study/retrieval_comparison.json --output week08/study/retrieval_fusion/holdout200.json
```

默认读取 `rerank` 标签对应的权重。复测写出 [原 100 条](retrieval_fusion/original100.json) 与 [另 200 条](retrieval_fusion/holdout200.json) 的配置、指标、候选和逐查询结果。历史 [retrieval_comparison.json](retrieval_comparison.json) 保持不变。用 `--recall_k` 调整纯精排深度，用 `--fusion_k` 调整融合深度。

在上述权重不变的情况下，用 `--bm25_k 100` 加入 BM25 前置对照，结果写入 [原 100 条](retrieval_bm25/original100.json) 与 [另 200 条](retrieval_bm25/holdout200.json)：

```powershell
python -B week08/study/compare_retrieval.py --device cuda --bm25_k 100
python -B week08/study/compare_retrieval.py --device cuda --bm25_k 100 --n_queries 200 --seed 43 --exclude_queries_from week08/study/retrieval_comparison.json --output week08/study/retrieval_bm25/holdout200.json
```
