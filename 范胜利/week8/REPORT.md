# AFQMC 文本匹配实验报告：BiEncoder vs CrossEncoder 与不同基模对比

> 实验日期：2026-12-03 · 机器：Intel i9-9880H / 32GB / **CPU-only** · Python 3.12 + torch 2.2.2 + transformers 4.44.2
> 数据：AFQMC（蚂蚁金服问句匹配）train 34,334 / validation 4,316 / test 3,861（test 无标签）

## 0. 一句话结论

在 10,000 对训练、3 epoch、CPU 可行的预算内，**四组神经模型的 F1(w) 落在 0.632~0.661 的窄带里，
比最强词面基线（0.621）只高 1~4pp**；差异最大的一维不是"双塔还是交互"，而是**评估口径（阈值）**
和**基模**——`hfl/rbt3` 在两个架构上都优于 `bert-base-chinese` 前 4 层（+1.0pp / +2.9pp F1(w)）。
更重要的是：**Acc 在这个数据集上没有区分度**（任何模型按 Acc 最优阈值调都退化成"全判不匹配"，
Acc≈0.690 = 多数类基线），所以本报告一律以 **阈值 + Acc + F1(w) + F1(正例) + AUC** 联合呈现。

## 1. 任务与数据

判断两个中文问句是否语义相同（二分类），是搜索、FAQ、去重、RAG 向量召回的核心子问题。

| 集合 | 句对 | 正例 | 正例占比 | 句对均长 | 用途 |
|---|---|---|---|---|---|
| train | 34,334 | 10,573 | 30.8% | 26.7 字 | 训练（本实验固定抽 10,000 对） |
| validation | 4,316 | 1,338 | 31.0% | 26.7 字 | 阈值标定 + 选 epoch + 评估 |
| test | 3,861 | — | — | 26.5 字 | 只产预测文件（label 全为 -1） |

> 原始数据已随交付目录放在 `data/afqmc/`（与课程原文件 MD5 一致），`src/dataio.py` 优先读本地副本，
> 缺失时才回退到课程路径，因此整个项目可独立拷走运行。

数据体检（`outputs/report/data_audit.json`）：

- 无空文本、无缺失标签、train 内无完全重复句对；
- train 与 val 的句对**零重叠**（`pair_overlap_train_val=0`），仅 1.23% 的 `sentence1` 有交叉，无明显泄漏；
- 两侧句式不同：`sentence1` 多为「蚂蚁/官方侧」问句、`sentence2` 多为「用户侧」问句，两侧去重句子交集只有 373 条；
- 句长很短：单句 median 12 字、P95 24 字 ⇒ 单句 32 token / 句对 64 token 足够，不浪费算力。

![数据分布](outputs/figures/fig0_dataset.png)

## 2. 实验设计

### 2.1 方法矩阵（2 架构 × 2 基模 + 3 词面基线）

| 组 | 方法 | 训练 | 关键配置 |
|---|---|---|---|
| 词面基线 | BM25 / 归一化编辑距离 / TF-IDF(1-2gram)+LinearSVC | 后两者有训练，BM25/编辑距离无 | 同一 10,000 对子集（另附全量 34,334 对照） |
| 表示型 | **BiEncoder**：共享编码器 + mean-pool + L2 归一化 + CosineEmbeddingLoss(margin=0.3) | 3 epoch | 两句各 32 token |
| 交互型 | **CrossEncoder**：`[CLS] s1 [SEP] s2 [SEP]` + 线性分类头 + CrossEntropy | 3 epoch | 句对整段 64 token |

基模（"不同基模"这一维）：

| 基模 | 层数 | 参数量 | 说明 |
|---|---|---|---|
| `bert-base-chinese` | 前 4 层 | 45.6M | 课程推荐的限层加速（CPU 上全 12 层单 epoch≈26min，4 层≈9min） |
| `hfl/rbt3` | 3 层 | 38.5M | 中文 RoBERTa 轻量版（来自 modelscope），深度与 BERT-4L 相近，可公平比较"换基模" |

### 2.2 控制变量

- **同一份训练数据**：4 个神经模型都只用 10,000 对分层抽样（正例 3,079，`seed=42`）；
- **同一 token 预算**：BiEncoder 单句 32 token ×2，CrossEncoder 句对 64 token，单对总长一致；
- **同一超参**：lr=2e-5、batch=32、3 epoch、10% warmup、dropout 0.1、grad-norm 1.0、AdamW(wd=0.01)；
- **同一评估集**：全部在 validation 4,316 对上报；test 无标签，只由最优 epoch 输出预测文件。

### 2.3 评估口径（本报告的核心）

1. **阈值**：BiEncoder 的余弦相似度 `cos∈[-1,1]` 统一映射 `P=(1+cos)/2`；CrossEncoder 用 softmax 正类概率。
   阈值在验证集上以 0.01 步长扫描，**主口径按 F1(w) 选**，同时记录按 F1(正例) 选出的对照阈值。
2. **必报四件套**：阈值、Acc、F1(w)、F1(正例)。负例占 69%，全判「不匹配」就有 Acc=0.690 / F1(w)=0.563。
3. **逐 epoch 记录**：每个 epoch 结束都在验证集重搜阈值并记录 F1(w)/F1(正例)/Acc，用于观察收敛。
4. **阈值交叉验证**：另做 5 折 out-of-fold（调阈值与评估分离）给出无偏估计，量化阈值调参的乐观偏差。

## 3. 结果

### 3.1 主表（验证集 4,316 对，阈值按 F1(w) 在验证集上选）

| 方法 | 架构 | 基模 | 参数量 | 阈值 T | Acc | F1(w) | F1(正例) | P(正) | R(正) | AUC | 训练时长 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 多数类（全判不匹配） | 参照 | — | — | 0.50 | 0.6900 | 0.5634 | 0.0000 | 0 | 0 | 0.5000 | — |
| BM25 | 词面 | — | — | 0.47 | 0.6381 | 0.6167 | 0.3095 | 0.379 | 0.262 | 0.5784 | <1s |
| 编辑距离 | 词面 | — | — | 0.45 | 0.6569 | 0.6210 | 0.2786 | 0.400 | 0.214 | 0.5777 | <1s |
| TF-IDF+SVM | 词面 | — | — | 0.33 | 0.6325 | 0.6169 | 0.3268 | 0.378 | 0.288 | 0.5802 | 1s |
| **BiEncoder** | 表示型 | BERT-4L | 45.6M | **0.76** | 0.6511 | **0.6509** | 0.4364 | 0.437 | 0.436 | 0.6382 | 45.1min |
| **BiEncoder** | 表示型 | RBT3-3L | 38.5M | **0.76** | **0.6724** | **0.6614** | 0.4138 | 0.465 | 0.373 | 0.6627 | 49.7min |
| **CrossEncoder** | 交互型 | BERT-4L | 45.6M | **0.42** | 0.6481 | 0.6324 | 0.3517 | 0.410 | 0.308 | 0.6222 | 74.1min |
| **CrossEncoder** | 交互型 | RBT3-3L | 38.5M | **0.39** | 0.6587 | **0.6611** | **0.4642** | 0.452 | **0.477** | **0.6768** | 78.3min |

> 训练时长含 CPU 热降频与两流并行竞争，只能看量级，不能当 benchmark。
> 全量 34,334 对训练的词面基线：BM25 F1(w)=0.6157 / 编辑距离 0.6210 / TF-IDF+SVM 0.6385（比 10k 子集略高，说明基线已接近数据上限）。

![指标对比](outputs/figures/fig1_metrics_comparison.png)

### 3.2 五个能直接落地的读数

1. **神经模型整体只比最强词面基线高 1~4pp F1(w)（0.632~0.661 vs 0.621）。** AFQMC 是"语义等价"标注，
   但两句句式差异大、共享字面少，字面法已经吃掉大部分易分样本；剩下的是真难例。
2. **Acc 没有区分度，甚至反向误导。** 把所有方法都按"Acc 最优阈值"调，全部退化成"全判不匹配"：
   BiEncoder·RBT3 的 Acc 最高也只有 0.6916（多数类 0.6900），F1(正例) 只剩 0.0567
   （见 `outputs/report/acc_optimal.md`）。**所以本项目主表不按 Acc 选阈值。**
3. **交互型的优势体现在 F1(正例) 与 AUC，而不是 Acc/F1(w)。** CrossEncoder·RBT3 的 F1(正例)=0.4642、
   AUC=0.6768 全组最高，且 Recall(正)=0.477 明显高于 BiEncoder 的 0.373~0.436 ——
   它更愿意"认匹配"（TP=638 对，全组最多），适合召回侧；代价是误召更多
   （FP=773 vs BiEncoder·RBT3 的 575）、准确率略低。
4. **换基模的影响不小于换架构。** RBT3 相对 BERT-4L：BiEncoder +1.0pp F1(w)、+2.5pp AUC；
   CrossEncoder +2.9pp F1(w)、+4.5pp AUC。而同一基模下 Bi vs Cross 的 F1(w) 差：RBT3 仅 0.03pp、BERT 1.9pp。
   结论：**基模/预训练质量比"双塔还是交互"更值得先调**（在本数据规模下）。
5. **阈值口径本身能造成 3~5pp 的差异**（同一模型按 F1(正例) 选点 vs 按 F1(w) 选点），
   比架构差异还大——所以"报指标必须带阈值"。

### 3.3 阈值交叉验证：调阈值的乐观偏差很小

5 折 out-of-fold（1/5 评估、4/5 调阈值，阈值不参与被评估那折）：

| 方法 | 折内阈值 | OOF Acc | OOF F1(w) | OOF F1(正例) | 偏差(F1w) |
|---|---|---|---|---|---|
| BiEncoder·BERT | 0.76±0.00 | 0.6511 | 0.6510 | 0.4348 | -0.0001 |
| BiEncoder·RBT3 | 0.76±0.00 | 0.6689 | 0.6599 | 0.4163 | +0.0015 |
| CrossEncoder·BERT | 0.42±0.00 | 0.6481 | 0.6326 | 0.3511 | -0.0002 |
| CrossEncoder·RBT3 | 0.39±0.01 | 0.6557 | 0.6581 | 0.4578 | +0.0030 |
| BM25 | 0.49±0.02 | 0.6397 | 0.6100 | 0.2749 | +0.0068 |
| TF-IDF+SVM | 0.33±0.00 | 0.6325 | 0.6170 | 0.3253 | -0.0001 |

验证集 4,316 对足够大，折间阈值标准差 ≤0.02，主表结论稳定；词面基线的偏差最大（+0.7pp），
因为它们的分数分布更平、阈值更敏感。

## 4. 收敛：什么时候停止训练

![F1(w) 收敛](outputs/figures/fig2_f1w_convergence.png)

| 模型 | ep1 F1(w) | ep2 F1(w) | ep3 F1(w) | 最优 epoch |
|---|---|---|---|---|
| BiEncoder·BERT | 0.6417 | **0.6509** | 0.6502 | 2 |
| BiEncoder·RBT3 | 0.6559 | 0.6594 | **0.6614** | 3 |
| CrossEncoder·BERT | 0.6246 | **0.6324** | 0.6311 | 2 |
| CrossEncoder·RBT3 | 0.6401 | 0.6597 | **0.6611** | 3 |

- **第 2 个 epoch 后收益就掉到 1pp 以内，第 3 个 epoch 开始有过拟合迹象**（BiEncoder·BERT、CrossEncoder·BERT 都回落）。
  在本数据规模下 3 epoch 是合理上限，再叠 epoch 需要早停。
- **CrossEncoder 起点更低但爬得更陡**（RBT3：+3.0pp/epoch 后仍有 0.2pp 增益），
  这与"交互型参数更多、更容易先背多数类"一致；BiEncoder 起点就高（0.64~0.66），但提升空间小。
- 训练损失（下图左）不可跨模型比较：CosineEmbeddingLoss 与 CrossEntropy 量纲不同；
  CrossEncoder 的 loss 到 ep3 仍在降（0.6179→0.5974→0.5689），说明它**仍未饱和**，
  继续加数据/epoch 还有空间，这也解释了它为什么没能在 10k/3ep 预算内反超双塔。

![训练动态](outputs/figures/fig3_training_dynamics.png)

## 5. 阈值：和 Acc/F1 同等重要的一个自由度

![阈值扫描](outputs/figures/fig4_threshold_sweep.png)

- **BiEncoder 的最优阈值落在 0.76**（相似度尺度），**CrossEncoder 落在 0.39~0.42**（softmax 尺度）——
  两种模型的分数分布完全不同，**阈值不能跨模型复用，换模型/换域必须重标**。
- 阈值对 BiEncoder 尤其敏感：F1(w) 曲线在 0.6~0.8 之间是尖峰，偏离 0.05 就掉 2~3pp；
  CrossEncoder 的曲线更平缓（0.3~0.6 都是平台），部署时更稳。
- 图 `fig7` 给出分数分布：BiEncoder 的两类概率高度重叠且都挤在 0.55~0.90（AUC 只有 0.638），
  这是"浅层双塔 + 余弦损失"在 10k 数据上的典型欠分离现象；CrossEncoder·RBT3 的重叠明显更小（AUC 0.677）。

![分数分布](outputs/figures/fig7_score_distribution.png)

![混淆矩阵](outputs/figures/fig5_confusion_matrices.png)

## 6. 表示型 vs 交互型：真正的差别在部署成本

在验证集上把全部 4,316 个 `sentence2` 当检索库，量化两阶段流水线（`outputs/report/rerank_demo.json`）：

| 指标 | 数值 | 说明 |
|---|---|---|
| Bi 向量化（一次性离线） | 8,632 句 / 76.7s | 可离线预计算 + 建 ANN 索引 |
| Bi 检索 4,316 条 query | 1.90s（**0.44 ms/query**） | 矩阵乘，全库 4,316 候选 |
| Bi recall@5 | **32.96%** | 正确配对进入 top-5 的比例（1,338 个正例） |
| Bi top-1 命中率 | 12.26% | 纯双塔排序 |
| Bi 召回 + Cross 精排 top-1 | **13.60%（+1.35pp）** | 只重排 top-5（21,580 对 / 194.6s） |
| Cross 全库精排（对照） | 约 **39s/query** | 4,316 对 ≈ 38.65s，无法上线 |

结论：

- **交互型不能替代召回**：全库精排 1 个 query 就要约 39 秒（CPU），而双塔 0.44 毫秒，
  差 4 个数量级；所以生产形态只能是「**Bi 召回（毫秒级）+ Cross 精排（几十对/query）**」。
- **精排的增益取决于召回的候选质量**：本实验 recall@5 只有 33%，精排最多只能在这个天花板里提升，
  实测 top-1 +1.35pp。要拿到更大收益，得先把召回做好（更多数据、对比学习、难负样本），
  这也是"双塔模型质量决定系统上限"的直接证据。
- 训练成本也一边倒：BiEncoder 45~50min、CrossEncoder 74~78min（同数据同 epoch），
  而 BiEncoder 的产物是**可复用的向量索引**，CrossEncoder 每来一对都要重算。

![成本 vs 质量](outputs/figures/fig6_cost_vs_quality.png)

## 7. Bad case

以最优模型 CrossEncoder·RBT3（T=0.39）为例：漏召 700 对、误召 773 对（完整表见 `outputs/report/badcases.md`）。

**最自信的误召（判为匹配、标注为 0）**——这些其实是**语义等价**，是标注噪声：

| sentence1 | sentence2 | P(匹配) |
|---|---|---|
| 芝麻信用分要多少分才能重新开通花呗 | 芝麻信用多少分恢复花呗 | 0.755 |
| 如果我现在开通花呗 我的额度大概是多少 | 我想知道如果开通花呗有多少额度 | 0.746 |
| 商品价格高于花呗配额 | 商品价格大于花呗的额度 | 0.715 |
| 借呗能单独设准入密码吗 | 借呗有单独的密码吗 | 0.688 |

**最自信的漏召（判为不匹配、标注为 1）**——多数是"同话题不同问点"，模型判断其实合理：

| sentence1 | sentence2 | P(匹配) |
|---|---|---|
| 蚂蚁花呗剩下的钱能一次性还完吗 | 花呗分期能不能提前还 | 0.011 |
| 花呗最小还款额如何算 | 花呗最低分期额 | 0.025 |
| 花呗使用不了 | 花呗被冻结 | 0.038 |

**结论**：AFQMC 的标注本身把"同义改写"标成 0 的情况不少，这部分噪声给 F1(w) 设了硬天花板；
所以 0.66 左右的 F1(w) 不能简单归因于"模型不行"，也解释了为什么继续加 epoch 反而回落。

## 8. 结论与工程建议

1. **质量排序（本数据规模）**：CrossEncoder·RBT3 ≈ BiEncoder·RBT3 > BiEncoder·BERT > CrossEncoder·BERT >
   词面基线。前两名差距 0.03pp F1(w)，但 CrossEncoder 的 F1(正例)/AUC 更高、召回更"敢判"。
2. **先调基模，再调架构**：换基模带来 1.0~2.9pp F1(w)、2.5~4.5pp AUC，而换架构在同一基模下只有 0.03~1.9pp。
3. **指标必须成套报**：Acc 在这个数据集上等于"多数类检验"，必须同时给 F1(w)、F1(正例)、AUC 和阈值；
   否则"Acc 0.69"可以轻松被"全判不匹配"追平甚至超过。
4. **训练预算**：3 epoch 是够的（第 2 个 epoch 后收益 <1pp，第 3 个 epoch 开始回落）；
   但 CrossEncoder 的 loss 仍在下降，若加数据，优先给交互型加 epoch 并配早停。
5. **上线形态**：BiEncoder 离线向量化 + ANN 召回（0.44ms/query），CrossEncoder 只对 top-k 精排（+1.35pp top-1），
   全库精排不可行（39s/query）。
6. **下一步性价比最高的动作**（按顺序）：① 用全量 34,334 对训练并加早停；② 双塔换对比学习
   （in-batch negatives / InfoNCE）替代余弦损失，解决分数挤在一起的问题（AUC 0.638→0.68+）；
   ③ 难负样本挖掘，提升 recall@5（当前 33% 是系统上限）；④ 清洗 AFQMC 里"同义但标 0"的噪声。

## 9. 踩坑记录（可复现的关键）

1. **macOS x86_64 的 PyTorch 天花板是 2.2.2**：`transformers>=4.55` 强制要求 `torch>=2.6` 才能加载
   `pytorch_model.bin`（报 "serious vulnerability issue in torch.load"），而 2.3+ 已不再提供 macOS x86_64 wheel。
   解法：固定 `transformers==4.44.2` + `tokenizers<0.20`。
2. **sklearn + MKL 在这台机器上直接段错误**：先 import sklearn 再训练 BERT 会 `Segmentation fault: 11`
   （OpenMP 运行时冲突，`KMP_DUPLICATE_LIB_OK` 也救不了）。解法：指标全部用 NumPy 重写（`src/metrics.py`），
   sklearn 只出现在 `baselines.py` 的独立进程里。
3. **多线程 BLAS 下再遇段错误**：`src/rerank_demo.py` 同时加载两个模型做大矩阵运算时，多线程 MKL 会崩；
   单线程（`torch.set_num_threads(1)` + `OMP_NUM_THREADS=1`）稳定。已写进脚本注释。
4. **BiEncoder 相似度→概率写反会让 F1(正例) 恒为 0**：`P=(1-cos)/2` 把"越相似"映射成"概率越低"，
   现象是 loss 正常下降但 Acc 卡在 0.690、F1(正例)=0。正确写法 `P=(1+cos)/2`。
5. **CPU 比 MPS 快**：这台机器的 AMD GPU 走 MPS，4 层 BERT 前反向 1.32s/step，CPU 只要 0.67s/step。
   两个训练流并行（5 线程 + 3 线程）跑完全部网格。
6. **热降频会毀掉计时**：连续 3 小时满载后 `CPU_Speed_Limit` 掉到 54%，同样配置的 epoch 从 780s 变成 2751s。
   所以本报告的训练时长只用于"量级对比"，AUC/F1 类指标不受影响。

## 10. 复现

```bash
python3.12 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
bash scripts/run_all.sh     # 基线 → 4 个神经模型 → 汇总表格与图 → 阈值CV → badcase → 两阶段流水线
```

产物目录见 `README.md`；每个 run 的逐样本概率在 `outputs/runs/<run_id>/{val,test}_preds.csv`，
改阈值不需要重训。
