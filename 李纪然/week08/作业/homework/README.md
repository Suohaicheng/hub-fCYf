# 第八周作业 · 换数据集练 BiEncoder / CrossEncoder

> **作业要求**：更换数据集 → 练习训练 BiEncoder 与 CrossEncoder → 可以使用不同基模 → 作业放在单独文件夹。
>
> 本文件夹（`homework/`）就是这次作业的完整交付：代码、数据、训练日志、checkpoint、评估结果、图表、Bad Case 与实验报告。

---

## 0. 一页速览

| 项目 | 本次作业的做法 |
|---|---|
| **数据集** | 训练/主评测换成 **LCQMC**（通用开放域问句，30k 训练 / 8.8k val / 12.5k test），**不再用课程主线的 AFQMC 训练** |
| **域外评测** | **BQ Corpus**（银行客服，8.6k）与 **AFQMC**（金融，4.3k）只做测试，检验跨域泛化与阈值漂移 |
| **BiEncoder** | 共享 4 层 BERT + mean pooling + L2 归一化；**CosineEmbeddingLoss** 为主，另做 **TripletLoss** 消融 |
| **CrossEncoder** | `[CLS] s1 [SEP] s2 [SEP]` + 4 层 BERT + 二分类头；**CrossEntropyLoss** |
| **不同基模** | 3 个同结构中文基模：`bert-base-chinese` / `chinese-roberta-wwm-ext` / `chinese-macbert-base`（只换预训练权重） |
| **实验规模** | 7 组训练（3 基模 × 2 架构 + 1 组损失消融）+ 2 个词面基线 + 4 数据集 × 2 种阈值口径（frozen / recalibrated）的统一评测 |
| **硬件** | Apple M1 Pro（MPS），单卡串行，全部训练约 45 分钟（7 组训练 + 评测） |
| **一键复现** | `bash run_all.sh`（依赖见 `requirements.txt`） |

**核心结果**（LCQMC test 12,500 对，阈值在 LCQMC val 上标定）：

| 方法 | test Acc | test F1(w) | test F1(+) | 训练耗时 |
|---|---:|---:|---:|---:|
| **Cross·MacBERT** | **0.8203** | **0.8178** | **0.8393** | 5 min |
| Cross·RoBERTa | 0.8139 | 0.8108 | 0.8350 | 5 min |
| Cross·BERT | 0.8099 | 0.8065 | 0.8323 | 5 min |
| Bi·RoBERTa·Cos | 0.8024 | 0.8007 | 0.8193 | 5 min |
| Bi·MacBERT·Cos | 0.7814 | 0.7770 | 0.8083 | 5 min |
| Bi·BERT·Cos | 0.7654 | 0.7593 | 0.7977 | 6 min |
| Jaccard（词面基线） | 0.6845 | 0.6830 | 0.6615 | 0 |
| BM25（词面基线） | 0.6709 | 0.6670 | 0.6310 | 0 |

> Bi 的阈值在 LCQMC val 上标定（0.834~0.904），Cross 用 argmax(0.5)。
> 若 Cross 也改用 val 标定的概率阈值，test F1(w) 还能到 **0.8312~0.8436**（见 `docs/THRESHOLD_TRANSFER.md`）。

一句话结论：**换数据集之后，「双塔召回 + 交互精排」的结论依然成立，但阈值必须重标（跨域沿用旧阈值会掉 20~30 个点），而且词面基线在 LCQMC 上比在 AFQMC 上更强 —— 数据集本身的「字面重叠度」决定了 BERT 的增益大小。**

---

## 1. 作业要求对照

| 要求 | 完成情况 | 在哪看 |
|---|---|---|
| 更换数据集 | AFQMC → LCQMC 训练；BQ/AFQMC 只做域外测试；数据统计与来源见 `data/README.md` | `data/README.md`、`docs/EXPERIMENT_LOG.md` |
| 训练 BiEncoder | CosineEmbeddingLoss（3 基模）+ TripletLoss（1 组消融） | `train_biencoder.py`、`outputs/logs/bi_*` |
| 训练 CrossEncoder | 二分类交叉熵（3 基模） | `train_crossencoder.py`、`outputs/logs/cross_*` |
| 使用不同基模 | BERT / RoBERTa-wwm-ext / MacBERT，结构与超参完全一致 | `models/README.md`、`RESULTS.md` 表 1 |
| 作业单独成文件夹 | 本 `homework/` 目录，自带数据、脚本、结果、报告 | 本文件 |
| 统一评测口径 | Acc / F1(weighted) / F1(正例)，阈值在 val 上搜 201 点 | `common/metrics.py`、`RESULTS.md` |
| 可复现 | 固定 seed、超参写进日志与 checkpoint、一键脚本 | `run_all.sh`、`docs/EXPERIMENT_LOG.md` |

---

## 2. 为什么换 LCQMC

| | AFQMC（课程主线） | **LCQMC（本次作业）** |
|---|---|---|
| 领域 | 金融 / 蚂蚁业务 | **通用开放域**（贴吧、知道、问答社区） |
| 正例占比 | 30.8%（train）/ 31.0%（val） | **58.4%（train）/ 50.0%（val、test）** |
| 句对总长 p95 | 46 字 | **37 字** |
| 标注口径 | 「是不是同一个业务问题」 | **「是不是同一个意思」**（同义改写多） |
| 作用 | 金融域内、类别不均衡 | **换域 + 换类别比例，检验方法是否还成立** |

### 2.1 数据画像（EDA）

| 数据 | 条数 | 正例 | 句对长度 p50 / p95 | 正例平均字面 Jaccard | 负例平均 Jaccard |
|---|---:|---:|---:|---:|---:|
| LCQMC train | 30,000 | 58.4% | 20 / 37 | — | — |
| LCQMC val | 8,802 | 50.0% | 24 / 37 | 0.498 | 0.362 |
| LCQMC test | 12,500 | 50.0% | 19 / 28 | **0.538** | 0.367 |
| BQ val（域外） | 8,620 | 50.2% | 21 / 44 | **0.144** | 0.063 |
| AFQMC val（域外） | 4,316 | 31.0% | 25 / 46 | **0.210** | 0.188 |

（Jaccard 用字符 bigram 计算，就是 `baselines.py` 里的词面重叠度。）

三个直接结论：

1. **LCQMC 的字面重叠远高于 BQ/AFQMC**：正例平均 Jaccard 0.50~0.54，而银行/金融只有 0.14/0.21。
   这决定了「词面基线在 LCQMC 上很强；到 BQ 一旦沿用源域阈值就会崩，重标后又能回到 0.66」
   —— 语义匹配的增量在不同域里大小不同，阈值的影响也更大。
2. **LCQMC test 比 val 更「字面相似」**：正例 Jaccard 0.498 → 0.538，所以同一个 Jaccard 阈值
   在 val 上 F1(w)=0.6374，搬到 test 上反而 0.6830（跨 split 也有分布漂移）。
3. **类别比例换了**：AFQMC 31% 正例 → LCQMC 50%，所以「全判负例」的 Acc 托底效应消失，
   Acc 与 F1(w) 会重新接近；但 AFQMC 上仍必须看 F1(正例)。

换域名之后，所有旧结论都要重新验证三件事：

1. **阈值**：LCQMC 的相似度分布与 AFQMC 不同，课程里 0.55 的阈值不能直接搬；
2. **基模**：更强的预训练权重（RoBERTa-wwm / MacBERT）在小数据上还值不值；
3. **词面基线**：LCQMC 字面重叠高，BM25/Jaccard 会比在 AFQMC 上更强，BERT 的增益会被压缩。

> LCQMC 与 BQ/AFQMC 的**领域**不同，正好组成「通用 → 银行 / 金融」的跨域测试；
> 而 LCQMC 的 val 与 test 本身分布也有差异，这给「阈值与分布漂移」提供了同域内的例子。

---

## 3. 方法

### 3.1 BiEncoder（表示型 / 双塔）

```
s1 → BERT(共享) → mean pooling → Dropout → L2 归一化 → u
s2 → BERT(共享) → mean pooling → Dropout → L2 归一化 → v
score = cos(u, v) = u·v          （归一化后内积即余弦）
```

- **CosineEmbeddingLoss**：正例 `1 − cos(u,v)`；负例 `max(0, cos(u,v) − margin)`，`margin=0.3`。
- **TripletLoss**：`max(0, d(a,p) − d(a,n) + margin)`；向量已归一化，欧氏距离与余弦距离单调等价。
- **推理形态**：训练时成对进、推理时分开进 —— 文档可以离线编码成向量，query 只编码一次，配合 ANN 做到 O(1) 查询。

### 3.2 CrossEncoder（交互型 / 精排）

```
[CLS] s1 [SEP] s2 [SEP] → BERT 全层跨句 Self-Attention → h[CLS] → Linear → logits(2)
loss = CrossEntropy(logits, label)
```

- 同一份 `(sentence1, sentence2, label)` 数据换一种「读法」，不需要额外构造样本。
- **推理形态**：每个候选一次完整前向 → O(N)；只适合对召回结果 Top-K 精排。

### 3.3 评测口径（所有方法共用）

- **三指标同时报**：`Acc` / `F1(weighted)` / `F1(正例)`。LCQMC 测试集 50:50，BQ 约 50:50，AFQMC 31:69 —— 不报 F1(正例) 会被多数类托底。
- **阈值**：Bi 输出余弦相似度、Cross 输出概率，都在 val 上等距搜 **201 个阈值**取 F1(w) 最高点；Bi 的阈值写进 checkpoint，推理直接读。
- **两种口径**：
  - `frozen`：沿用训练域标定的阈值（线上真实口径）；
  - `recalibrated`：在目标数据集上重新搜阈值（上限参考，用来说明「阈值漂了多少」）。
- **选 checkpoint**：按 val F1(w) 选（与课程一致），不按 test 选，避免信息泄漏。

---

## 4. 实验设置

| 项 | 值 |
|---|---|
| 训练数据 | LCQMC 30,000 对（正例 58.4%） |
| 验证/测试 | LCQMC val 8,802 / test 12,500 |
| 域外测试 | BQ val 8,620 · AFQMC val 4,316 |
| 基模 | bert-base-chinese / chinese-roberta-wwm-ext / chinese-macbert-base（12 层 → 取前 4 层） |
| 训练轮数 | **2 epochs**（算力取舍，见下） |
| batch size | 64 |
| 学习率 | 3e-5，warmup 10%，线性衰减；分类头/输出头 ×5（Bi 的 head 组实际只有 dropout） |
| 最大长度 | Bi 单句 64；Cross 句对 128（截断到上限，padding 按 batch 内最长动态做） |
| 随机种子 | 42 |
| 优化 | AdamW，weight_decay 0.01，无梯度裁剪（MPS 上逐参数裁剪极慢，3e-5 也不需要） |
| 设备 | Apple M1 Pro / MPS（PyTorch 2.14，transformers 4.55） |

### 为什么是 4 层

12 层全量在 M1 Pro 上单 epoch 约 10 分钟，7 组实验要 3 小时以上；取前 4 层（约 1/3 计算量）保留预训练的低层语言知识，足够把「两种范式 + 换基模」的对比做出来。

同理，训练预算定为 **2 epochs × 30k pairs、batch 64、lr 3e-5**：训练曲线显示 1→2 epoch 各模型仍在涨（见 `docs/EXPERIMENT_LOG.md`），2 epoch 是本次预算下的折中，把 7 组实验压到 45 分钟内。这是**算力取舍，不是方法结论** —— `--layers -1`、`--epochs 3` 可以复现更重的配置。

---

## 5. 结果

> 完整表格（含每 epoch 曲线、逐数据集阈值）见 **[RESULTS.md](RESULTS.md)** 与 **[docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)**。

### 5.1 训练域：LCQMC test

LCQMC test（12,500 对，50:50），Bi 用 val 标定的余弦阈值，Cross 用 argmax：

| 方法 | 阈值 | Acc | F1(w) | F1(正例) | AUC |
|---|---:|---:|---:|---:|---:|
| Bi·BERT·Cos | 0.834 | 0.7654 | 0.7593 | 0.7977 | 0.8896 |
| Bi·RoBERTa·Cos | 0.897 | 0.8024 | 0.8007 | 0.8193 | 0.9019 |
| Bi·MacBERT·Cos | 0.856 | 0.7814 | 0.7770 | 0.8083 | 0.9011 |
| Bi·BERT·Trip | 0.904 | 0.7818 | 0.7810 | 0.7684 | 0.8649 |
| Cross·BERT | 0.5 | 0.8099 | 0.8065 | 0.8323 | 0.9314 |
| Cross·RoBERTa | 0.5 | 0.8139 | 0.8108 | 0.8350 | 0.9327 |
| **Cross·MacBERT** | 0.5 | **0.8203** | **0.8178** | **0.8393** | **0.9349** |
| BM25 | 37.59 | 0.6709 | 0.6670 | 0.6310 | 0.7469 |
| Jaccard | 0.460 | 0.6845 | 0.6830 | 0.6615 | 0.7533 |

四个观察：

1. **BERT 全面超过词面基线**：最好的 Cross·MacBERT 比 BM25 高 **15.1** 个点、比 Jaccard 高 **13.5** 个点（F1(w)）。
   但要注意 LCQMC 的正例字面 Jaccard 有 0.54，词面基线本身已经很强 —— 换成 BQ 这种低重叠域，差距会变。
2. **同基模下 Cross > Bi**：BERT 上 +4.7、MacBERT 上 +4.1、RoBERTa 上 +1.0（F1(w)）；
   在 val 上差距更明显（0.803 vs 0.749）。这正是「全层交互更准」的代价与收益。
3. **test 比 val 容易**：所有模型 test 都高于 val（Bi 0.7346→0.7593，Cross 0.8029→0.8178）。
   原因在第 2 节：LCQMC test 正例字面重叠 0.538 > val 0.498。**用 val 选模型是保守的**，但也说明
   「同域不同 split」也有分布差，单看一个验证集不够。
4. **阈值是最便宜也最容易忽略的超参**：Bi 如果图省事用 0.5，test F1(w) 只有 **0.6125**（用 val 标定是 0.7593，差 **14.7** 个点）；
   Triplet 用 0.5 更是掉到 **0.3522**。这不是模型问题，是切点问题。

### 5.2 换基模：同结构、同数据、同超参

三个基模结构完全相同（45.6M 可训练参数、4 层、768 隐层），只换预训练权重：

| 基模 | Bi val | Bi test | Cross val | Cross test |
|---|---:|---:|---:|---:|
| bert-base-chinese | 0.7346 | 0.7593 | 0.7892 | 0.8065 |
| chinese-roberta-wwm-ext | **0.7559** | **0.8007** | 0.7961 | 0.8108 |
| chinese-macbert-base | 0.7486 | 0.7770 | **0.8029** | **0.8178** |

- **Bi 对预训练质量更敏感**：RoBERTa-wwm 比 BERT 高 **+4.1**（test F1(w)），MacBERT +1.8。
  Bi 要在预训练权重之上重新学一个「句向量空间」，低层语言知识越强，起点越高。
- **Cross 的收益被架构吃掉了大半**：RoBERTa +0.4、MacBERT +1.1。全层交互已经把信号用得很满，
  换权重只能挤出一点。
- **排名在不同架构上不一致**：Bi 上 RoBERTa 最好，Cross 上 MacBERT 最好。
  单 seed + 2 epoch 的波动足以把 1 个点以内的差距翻过来（课程也提醒过单 seed 波动）。
  所以结论只能是：**换基模有收益，但收益小于换架构（+4~5）和换数据（+10 以上）**。
- 好消息：三者同参数量、同训练时间（5~6 分钟），换基模几乎零成本，值得作为第一个尝试的变量。

### 5.3 损失函数：Cosine vs Triplet

同一个 Bi·BERT，只换损失：

| 损失 | val F1(w) | test F1(w) | test F1(+) | 最优阈值 | 阈值 0.5 时 test F1(w) | BQ 冻结阈值 F1(w) |
|---|---:|---:|---:|---:|---:|---:|
| CosineEmbeddingLoss | **0.7346** | 0.7593 | **0.7977** | 0.834 | 0.6125 | **0.4634** |
| TripletLoss | 0.7088 | **0.7810** | 0.7684 | 0.904 | **0.3522** | 0.3468 |

这是一个典型的「结论会被口径翻转」的例子：

- 按 **val**（选模型的口径），Cosine 赢 2.6 个点；
- 按 **test F1(w)**，Triplet 反而高 2.2 个点；
- 但按 **test F1(正例)**，Cosine 又赢 2.9 个点（0.7977 vs 0.7684）；
- Triplet 的最优阈值是 **0.904**（不是 0.5），一旦用 0.5 就崩到 0.3522；
  在 BQ 上沿用 LCQMC 阈值更是只有 0.3468，重标后能到 0.6681 —— 波动极大。

原因和课程一致：**Triplet 只约束「谁比谁近」，不约束绝对相似度**，所以分数尺度更偏、
阈值更关键、跨域更脆。本次作业的结论是：**默认用 Cosine，Triplet 需要更难负例和更多数据才可能赢**。

### 5.4 域外泛化与阈值漂移

统一规则：**阈值只在 LCQMC val 上标定，然后原样搬到目标集**（Bi 与 Cross 完全对称，
Cross 不再用 argmax），括号里是目标集自己重新标定的最优 F1(w) 与阈值。

| 方法 | val 阈值 | LCQMC test | BQ val（银行） | AFQMC val（金融） |
|---|---:|---|---|---|
| Bi·BERT·Cos | 0.834 | 0.7593（0.8077 @ 0.945） | **0.4634**（0.6495 @ 0.404） | 0.6166（0.6200 @ 0.854） |
| Bi·RoBERTa·Cos | 0.897 | 0.8007（0.8221 @ 0.942） | **0.4358**（0.6545 @ 0.548） | 0.6051（0.6254 @ 0.846） |
| Bi·BERT·Trip | 0.904 | 0.7810（0.7856 @ 0.895） | **0.3468**（0.6681 @ 0.550） | 0.5765（0.6274 @ 0.789） |
| Cross·BERT | 0.655 | 0.8312（0.8522 @ 0.875） | **0.4308**（0.6838 @ 0.015） | 0.6165（0.6305 @ 0.400） |
| Cross·RoBERTa | 0.615 | 0.8295（0.8584 @ 0.834） | **0.4257**（0.6608 @ 0.015） | 0.6156（0.6357 @ 0.290） |
| Cross·MacBERT | 0.674 | **0.8436**（0.8581 @ 0.874） | **0.4110**（0.6754 @ 0.015） | 0.6174（0.6465 @ 0.210） |
| BM25 | 37.59 | 0.6670（0.6794 @ 32.996） | 0.4058（0.6615 @ 9.408） | 0.6090（0.6163 @ 32.375） |

（完整 9 行见 [docs/THRESHOLD_TRANSFER.md](docs/THRESHOLD_TRANSFER.md)，热力图见 `outputs/figures/threshold_drift.png`。）

四个结论：

1. **同域不同 split 也会漂**：Bi 在 val 上标定 0.834，test 的最优阈值是 **0.945**，
   差 0.11；重标后 test F1(w) 从 0.7593 变 **0.8077**（+4.8）。
   Cross 同理（0.655 → 0.875，+4.6）。所以「验证集标定、测试集直接用」并不是零成本。
2. **跨域漂移远大于同域**：BQ 上 Bi 的最优阈值掉到 **0.40~0.56**，Cross 掉到 **0.015**；
   沿用 LCQMC 阈值，F1(w) 只剩 **0.35~0.50**，比重新标定低 **18~32** 个点。
   最极端的是 Triplet：0.3468 → 0.6681（+32.1）。
3. **AFQMC 的漂移小，但正例 F1 起不来**：阈值尺度与 LCQMC 接近（0.79~0.85），
   重标后 F1(w) 只涨 0.3~2 个点（Triplet 例外，+5.1 —— 它的阈值尺度最偏）；但 F1(正例) 只有 **0.28~0.43**，
   远低于 LCQMC 的 0.80+。说明金融域的差距主要不在阈值，而在「业务意图」的语义分布。
4. **即使重新标定，域外仍有 10~17 个点的真实差距**（BQ 0.65~0.68 vs 域内 0.80~0.84）。
   阈值只能修「切点」，修不了「模型没见过这个域」——要再往上走，需要域内数据微调或难负例。

还有一个反直觉的细节：在 BQ 上，Bi 用**中性的 0.5** 反而比用「LCQMC 标定的 0.834」更好
（0.6471 vs 0.4634）。原因是在源域上标定的高阈值，跨域后会把大量真正例一刀切掉。
**阈值是跟训练分布绑定的，不是跟模型绑定的。**

### 5.5 词面基线：BM25 / Jaccard

| 数据 | BM25 F1(w) | Jaccard F1(w) | 最好 Bi（Cos） | 最好 Cross |
|---|---:|---:|---:|---:|
| LCQMC test（阈值来自 val） | 0.6670 | 0.6830 | 0.8007 | 0.8178 |
| BQ val（各方法重标后） | 0.6615 | 0.6703 | 0.6545 | 0.6838 |
| AFQMC val（各方法重标后） | 0.6163 | 0.6134 | 0.6254 | 0.6465 |

- **LCQMC 上 BERT 明显更强**（+13~15 点）：LCQMC 有大量同义改写，词面方法抓不到。
- **BQ 上词面基线甚至略高于 Bi**（BM25 0.6615 vs Bi·RoBERTa 0.6545），只输 Cross 2 个点。
  BQ 是银行客服问句，同一业务的说法共享关键词（「改卡还款」「变更还款卡」），
  BM25 的 IDF 加权能抓住这些词；而 4 层 BERT 只见过 LCQMC，跨域后优势被吃掉。
- **AFQMC 上三者都在 0.61~0.65**：金融域对三个方法都不友好，这也解释了为什么课程里 AFQMC 的
  F1(正例) 只有 0.4 左右 —— 任务本身难，不是模型差。
- **词面方法的「优势」很依赖阈值**：BM25 在 BQ 上重标后 0.6615，沿用 LCQMC 阈值只有 0.4058。
  但 BM25 的分数是无界实数（37.59 / 9.41），本来就不能跨域沿用，这个对比只说明「量纲不能混用」。
- 一个同域内的反例：Jaccard 在 val 上 0.6374、在 test 上 0.6830，而 BM25 在 val 上 0.7016、test 上 0.6670。
  两个词面方法在 val/test 上排名互换 —— 再次说明单看一个 split 会得出相反结论。

结论：**BM25 适合做「没有标注时的锚」和混合检索的一路；有标注、且是同域时，Bi/Cross 的增益是实打实的。**

### 5.6 效率：O(1) 与 O(N) 的实测

在本机（M1 Pro / MPS）用真实 checkpoint 实测（`benchmark_latency.py` → `outputs/results/latency.json`）：

| 指标 | BiEncoder | CrossEncoder |
|---|---|---|
| 一次前向处理的单位 | 1 条句子 → 1 个向量 | 1 个句对 → 1 个分数 |
| 吞吐 | **1,556 句/秒**（0.64 ms/句） | **518 对/秒**（1.93 ms/对） |
| 1 万条候选 | 离线编码 **6.4 s**；查询 **~0.05 s** | 全量打分 **19.3 s** |
| 100 条候选 | 点积可忽略（<1 ms） | **0.19 s** |
| 100 万条 | 离线编码 **0.18 h（约 11 分钟）** + 毫秒检索 | 约 **32 分钟**，在线不可行 |

- 同样是「1 万条候选」，Bi 约 **0.05 s**、Cross 约 **19.3 s**，差 **约 400 倍** —— 这就是 O(1) 与 O(N)。
- 但 **Cross 只对 100 条精排只要 0.19 s**，完全可接受。所以生产形态是：
  **Bi 召回 Top-100（毫秒）→ Cross 精排（0.2 s）→ 阈值**，而不是二选一。
- 注意：Bi 的 45.6 ms 单 query 延迟里，向量编码（batch=1）占大头，矩阵乘几乎免费；
  这也说明「Bi 快」的前提是**文档向量已经离线算好**，冷启动建索引仍要 6.4 s / 万条。

---

## 6. Bad Case

见 **[docs/BADCASES.md](docs/BADCASES.md)**（自动生成，按「离阈值多远」排序，取最自信的错误）。

以 Bi·BERT（test 阈值 0.834）和 Cross·MacBERT（argmax）为例，LCQMC test 12,500 对：

| 模型 | FP（标负判相似） | FN（标正判不相似） | 离阈值 0.05 以内的错误占比 |
|---|---:|---:|---|
| Bi·BERT | 2,463 | 469 | FP 18% / FN 22% |
| Cross·MacBERT | 1,860 | 386 | FP 8% / FN 11% |

- **错误以 FP 为主**（约 5:1）：模型倾向把「词序/成分互换」「同一主题不同问法」判成相似。
  典型例子：`女人喜欢男人什么发型？` ↔ `男人喜欢女人什么发型？`（标 0，模型给 0.999）。
  这类其实接近标注口径的边界（也可能有标注噪声），不是纯模型错。
- **FN 多是短句、口语、省略、错别字**：`这是什么蜥蜴吃什么` ↔ `这是什么蜥蜴？`（标 1，Bi 只给 -0.001）。
  这类错误分数离阈值很远，**调阈值救不了**，只能靠更多数据/难负例。
- **只有 8%~22% 的错误在阈值附近**：说明阈值最多再捞 1~2 个点，
  剩下的大部分是「模型真的没学会」。这和课程「阈值能救差一点的样本，救不了模型坚信的样本」一致。

完整列表（每种模型 FP/FN 各 8 条）见 [docs/BADCASES.md](docs/BADCASES.md)。

---

## 7. 结论

1. **换数据集后主线结论仍然成立**：最佳 Bi·RoBERTa test F1(w) **0.8007**，最佳 Cross·MacBERT **0.8178**，
   分别比 BM25（0.6670）高 **13.4 / 15.1** 个点，比 Jaccard（0.6830）高 **11.8 / 13.5** 个点。
   「双塔召回 + 交互精排」不是 AFQMC 上的特例。
2. **Cross > Bi，但代价是 O(N)**：同基模 test F1(w) 高 **1.0~4.7** 点，val 上高 **4.0~5.5** 点；
   实测 1 万候选，Bi 查询约 **0.05 s**、Cross 全量打分 **19.3 s**（约 **400 倍**）。
   所以 Cross 只适合精排 Top-100（0.19 s），不适合全库。
3. **换基模：Bi 更敏感，Cross 收益小**。Bi 上 RoBERTa-wwm 比 BERT 高 **4.1** 点，MacBERT +1.8；
   Cross 上分别 +0.4 / +1.1。三模型同结构同参数量，换基模几乎零成本，但要预期
   「架构 > 数据 > 基模」的收益排序。
4. **损失：Cosine 更稳，Triplet 在本次设置下不推荐**。val 上 Cosine 赢 2.6 点；
   Triplet 的最优阈值 0.904，用 0.5 时 test F1(w) 崩到 **0.3522**，跨域 BQ 冻结阈值只有 **0.3468**。
   原因：Triplet 只约束相对距离，分数尺度不受约束。
5. **阈值是跟数据分布绑定的，不是跟模型绑定的**：同一模型 val→test 最优阈值差 **0.11**（0.834→0.945）；
   跨域 BQ 差 **0.4~0.6**（Bi 0.834→0.404，Cross 0.655→0.015）。
   沿用源域阈值，BQ 上损失 **18~32** 个点；重标后能拉回 0.65~0.68，但仍低于域内 0.80+。
6. **域外泛化有 10~17 个点的硬差距**：BQ 重标后 0.65~0.68、AFQMC 0.62~0.65，域内是 0.80~0.84。
   AFQMC 的 F1(正例) 只有 **0.28~0.43** —— 金融域的业务意图用 LCQMC 训不出来，
   要再往上走只能靠域内数据 / 难负例，而不是继续调阈值。
7. **数据集决定「BERT 看起来有多强」**：LCQMC 正例字面 Jaccard 0.54，词面基线已到 0.67~0.68，
   BERT 的增益是 12~15 点；BQ 字面重叠只有 0.14，BM25 重标后 **0.6615** 甚至略高于 Bi·RoBERTa（0.6545）。
   无标注冷启动时，BM25 仍是可靠的锚点与混合检索的一路。
8. **工程细节直接决定实验吞吐**：一次性 tokenize + batch 内动态 padding + 关闭 MPS 上逐参数的
   梯度裁剪，把 7 组实验从约 2 小时压到 **42 分钟**（单组 5~6 分钟），
   而所有结果（阈值、配置、逐对分数）都落盘，后续分析不需要重跑模型。

---

## 8. 怎么复现

### 8.1 环境

```bash
conda create -n week8 python=3.12 -y && conda activate week8
pip install -r requirements.txt
```

三个基模放到 `models/` 下（来源与下载命令见 `models/README.md`），目录结构：

```
models/bert-base-chinese/          models/chinese-roberta-wwm-ext/
models/chinese-macbert-base/       （每个目录都要有 pytorch_model.bin + vocab.txt）
```

### 8.2 只跑一条命令

```bash
# 单组实验：BiEncoder + BERT
python train_biencoder.py --model bert --loss cosine --epochs 2 --batch_size 64 --lr 3e-5
python evaluate.py --ckpt outputs/checkpoints/bi_bert_cosine_best.pt

# 单组实验：CrossEncoder + RoBERTa
python train_crossencoder.py --model roberta --epochs 2 --batch_size 64 --lr 3e-5
python evaluate.py --ckpt outputs/checkpoints/cross_roberta_best.pt
```

### 8.3 一键复现全部

```bash
bash run_all.sh          # 约 45 分钟（M1 Pro / MPS）
```

产物：

| 路径 | 内容 |
|---|---|
| `outputs/checkpoints/` | 7 个最优 checkpoint（权重 + 阈值 + 配置 + val 指标） |
| `outputs/logs/` | 每个 run 的 `_train.json` / `_steps.jsonl` / `_console.log` |
| `outputs/results/` | 每个 run 的四数据集评测结果（含逐对分数、阈值曲线） |
| `outputs/figures/` | 6 张报告图 |
| `RESULTS.md` / `docs/` | 自动生成的表格、实验日志、Bad Case |

> **提交/打包说明**：`models/`（约 1.2 GB）和 `outputs/checkpoints/`（约 1.3 GB）是本地权重与训练产物，
> 按课程惯例不随包分发。提交时排除这两个目录即可 —— 剩余代码 + 数据 + 日志 + 结果 + 图表约 **20 MB**，
> 所有表格、图、Bad Case 都能从 `outputs/results/` 与 `outputs/logs/` 直接复现。
> 拿到干净副本后，按 `models/README.md` 放回三个基模，`bash run_all.sh` 会重新生成 checkpoint 与全部结果。

### 8.4 冒烟测试（不训完整数据）

```bash
python train_biencoder.py --model bert --loss cosine --epochs 1 --limit 300 --tag smoke
python evaluate.py --ckpt outputs/checkpoints/bi_bert_cosine_smoke_best.pt --limit 300
```

---

## 9. 目录结构

```
homework/
├── README.md                  # 本报告
├── RESULTS.md                 # 自动生成的结果表
├── requirements.txt
├── run_all.sh                 # 一键复现
├── common/                    # 公共底座
│   ├── data.py                # 数据集注册 + 一次性 tokenize + 动态 padding
│   ├── model.py               # BiEncoder / CrossEncoder
│   ├── metrics.py             # 三指标 + 201 点阈值搜索
│   ├── log.py                 # 日志三件套
│   └── paths.py               # 基模注册表与路径解析
├── data/                      # LCQMC / BQ / AFQMC（含 README）
├── models/                    # 三个基模（含 README）
├── train_biencoder.py         # BiEncoder：cosine / triplet
├── train_crossencoder.py      # CrossEncoder：CE
├── evaluate.py                # 一个 checkpoint × 四数据集 × 两种阈值口径
├── baselines.py               # BM25 + 字符 Jaccard
├── make_report.py             # 汇总表格 + 6 张图
├── badcases.py                # Bad Case 分析
├── benchmark_latency.py       # O(1) vs O(N) 实测
├── threshold_transfer.py      # 统一「val 标定阈值迁移」口径
├── docs/                      # 实验日志、阈值迁移、Bad Case
└── outputs/                   # checkpoints / logs / results / figures
```

---

## 10. 局限与下一步

1. **算力受限**：只用 4 层、2 epochs、30k 训练对（LCQMC 全量 238k），**单 seed**。
   课程也提醒过单 seed 波动大（尤其 F1 正例），所以 1 个点以内的差距不要当结论；
   本次 7 组实验的排序在大方向上稳定，但具体数值会随 seed 动。
2. **没有做难负例挖掘**：Triplet 用的是离线随机负例；BM25 Top-K 负例、batch 内负例、
   模型高分负例都没做。这也是 Triplet 没赢的主要原因之一，是下一步最值得补的实验。
3. **没有真正的 ANN 索引**：latency 用矩阵乘 + `topk` 近似 FAISS，能说明量级，
   但真实索引还要算上建索引、内存、召回率。
4. **只有域外评测，没有域内微调对照**：BQ 自带 10k 训练集，用它微调再评 BQ val，
   才能回答「域适应能涨多少」。本次只回答了「直接迁移掉多少」。
5. **LCQMC val 与 test 分布不同**（test 更易、字面重叠更高），所以 test 数字偏乐观；
   反过来讲，val 选模型、test 报数这套流程本身会低估线上难度。
6. **没有跑 LLM zero-shot**：没有可用 API Key，且课程结论是「LLM 不当线上判定器」，
   本次按作业范围只做 Bi/Cross/词面基线。
7. **BiEncoder 的相似度分布非常集中在 0.9~1.0**（见 `score_distribution.png`），
   阈值从 0.83 移到 0.95，F1(w) 就差 4.8 个点，提示可以做温度缩放/对比学习校准。

下一步建议（按性价比排序）：

1. 用 BQ 训练集做域内微调（10k 对，约 2 分钟），量化域适应的收益；
2. 加 BM25 Top-K 难负例 + 3 seeds，把 Triplet 的结论做实；
3. 把 Bi 的分数做温度缩放/余弦退火校准，再对比「固定 0.5」与「val 标定」；
4. 用 FAISS 建 1 万 / 10 万级索引，测真实 Hit@10 / MRR，而不只是打分延迟。

---

## 附录 A · 超参

| run | 基模 | 架构 | 损失 | 训练耗时 | 最优 epoch |
|---|---|---|---|---:|---:|
| `bi_bert_cosine` | bert-base-chinese | BiEncoder | Cosine | 332 s | 2 |
| `bi_roberta_cosine` | chinese-roberta-wwm-ext | BiEncoder | Cosine | 325 s | 2 |
| `bi_macbert_cosine` | chinese-macbert-base | BiEncoder | Cosine | 303 s | 2 |
| `bi_bert_triplet` | bert-base-chinese | BiEncoder | Triplet | 254 s | 2 |
| `cross_bert` | bert-base-chinese | CrossEncoder | CE | 313 s | 2 |
| `cross_roberta` | chinese-roberta-wwm-ext | CrossEncoder | CE | 293 s | 2 |
| `cross_macbert` | chinese-macbert-base | CrossEncoder | CE | 284 s | 2 |

公共超参：4 层 / 2 epochs / batch 64 / lr 3e-5 / warmup 10% / AdamW wd=0.01 /
Bi max_len=64（单句）/ Cross max_len=128（句对）/ seed 42 / 无梯度裁剪。

环境：Python 3.12.15 · PyTorch 2.14.1 · transformers 4.55.0 · scikit-learn 1.9.1 ·
macOS（Apple M1 Pro, 16 GB, MPS）· 总耗时约 42 分钟（7 组训练 + 7 次四数据集评测 + 基线）。
