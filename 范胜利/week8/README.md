# week8 文本匹配（AFQMC）：BiEncoder vs CrossEncoder 及不同基模对比

> 任务：给两句中文问句，判断是否语义相同（二分类 · 有监督）。
> 数据：AFQMC train 34,334 / validation 4,316 / test 3,861（test 无标签），已随目录放在 `data/afqmc/`。
> 环境：**CPU-only**（Intel i9-9880H / 32GB），Python 3.12 + torch 2.2.2 + transformers 4.44.2。

## 1. 结果速览（验证集 4,316 对）

| 方法 | 基模 | 阈值 T | Acc | F1(w) | F1(正例) | AUC | 训练时长 |
|---|---|---|---|---|---|---|---|
| 多数类（全判不匹配） | — | 0.50 | 0.6900 | 0.5634 | 0.0000 | 0.5000 | — |
| BM25（词面基线） | — | 0.47 | 0.6381 | 0.6167 | 0.3095 | 0.5784 | <1s |
| 编辑距离（词面基线） | — | 0.45 | 0.6569 | 0.6210 | 0.2786 | 0.5777 | <1s |
| TF-IDF+SVM（词面基线） | — | 0.33 | 0.6325 | 0.6169 | 0.3268 | 0.5802 | 1s |
| **BiEncoder** | bert-base-chinese 4L | 0.76 | 0.6511 | 0.6509 | 0.4364 | 0.6382 | 45.1min |
| **BiEncoder** | hfl/rbt3 3L | 0.76 | **0.6724** | **0.6614** | 0.4138 | 0.6627 | 49.7min |
| **CrossEncoder** | bert-base-chinese 4L | 0.42 | 0.6481 | 0.6324 | 0.3517 | 0.6222 | 74.1min |
| **CrossEncoder** | hfl/rbt3 3L | 0.39 | 0.6587 | 0.6611 | **0.4642** | **0.6768** | 78.3min |

关键结论（详见 [REPORT.md](REPORT.md)）：

1. 神经模型只比最强词面基线高 1~4pp F1(w)——**AFQMC 的多数易分样本被字面法吃掉**；
2. **Acc 没有区分度**：按 Acc 最优阈值调，所有模型都退化成"全判不匹配"（Acc≈0.690=多数类）；
3. **换基模的影响不小于换架构**：rbt3 相比 BERT-4L 带来 +1.0~2.9pp F1(w)、+2.5~4.5pp AUC；
4. **交互型的价值在 F1(正例)/召回**（0.4642 / R=0.477，全组最高），**双塔的价值在成本**
   （离线向量化：0.44ms/query；全库精排 39s/query，差 4 个数量级）；
5. 3 epoch 已够（第 2 epoch 后收益 <1pp，第 3 epoch 开始回落），但 CrossEncoder 的 loss 仍在降。

## 2. 目录

```
src/
  dataio.py        数据读取、分层抽样、句对编码
  models.py        BiEncoder（mean-pool + L2）/ CrossEncoder（[CLS] 分类头）
  metrics.py       纯 NumPy 指标：阈值搜索 + Acc/F1(w)/F1(正例)/AUC
  train.py         统一训练脚本（--arch bi|cross --backbone bert|rbt3 --layers N）
  baselines.py     BM25 / 编辑距离 / TF-IDF+LinearSVC
  compare.py       汇总指标表 + 6 张对比图
  figs_extra.py    数据分布图 + 分数分布图
  threshold_cv.py  阈值 5 折交叉验证（无偏估计）
  badcases.py      漏召/误召 Top-N
  rerank_demo.py   「Bi 召回 + Cross 精排」两阶段流水线验证
  audit_data.py    数据体检
scripts/run_all.sh 一键复现（基线 → 4 个神经模型 → 图表 → 分析）
data/afqmc/        原始数据（train/validation/test.jsonl，随目录交付）
data/README.md     数据说明、MD5 校验、体检结果
outputs/
  runs/<run_id>/   config.json / metrics.json / epoch_log.jsonl / train.log / ckpt.pt
                   val_preds.csv（验证集逐样本概率）/ test_preds.csv（test 集预测）
  baselines/ts*/   基线指标与逐样本分数（ts10000=同子集，ts34334=全量）
  report/          metrics_table.{csv,md} / run_summary.json / data_audit.json
                   threshold_cv.{json,md} / acc_optimal.md / rerank_demo.json / badcases.md
  figures/         fig0 数据分布 / fig1 指标对比 / fig2 F1(w) 收敛 / fig3 训练动态
                   fig4 阈值扫描 / fig5 混淆矩阵 / fig6 成本vs质量 / fig7 分数分布
```

## 3. 复现

```bash
python3.12 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
bash scripts/run_all.sh
```

单模型：

```bash
.venv/bin/python src/train.py --arch cross --backbone rbt3 --layers 3 \
    --train_size 10000 --epochs 3 --max_len 64 --bs 32 --run_id cross_rbt3_10k
.venv/bin/python src/compare.py
```

## 4. 实现要点

1. **统一评估口径**：BiEncoder 输出连续相似度，映射 `P=(1+cos)/2`；CrossEncoder 用 softmax 正类概率。
   阈值在验证集上 0.01 步长扫描，按 F1(w) 选（同时记录 F1(正例) 最优阈值）；所有模型同一验证集。
2. **变量控制**：4 个神经模型共用同一份 10,000 对分层子集（正例 3,079，seed=42）、同一超参、
   同一 token 预算（双塔单句 32 ×2，交互型整段 64）。
3. **限层加速**：BERT-base-chinese 只用前 4 层（课程推荐设置），rbt3 原生 3 层，两者深度可比。
4. **踩坑**：macOS x86_64 的 torch 最高 2.2.2 ⇒ transformers 必须 4.44.2；
   sklearn 与 MKL 同进程会段错误 ⇒ 指标改纯 NumPy；
   多线程 BLAS 在 rerank 脚本里也会崩 ⇒ 单线程运行；
   连续满载 3 小时后 CPU 热降频到 54%，训练时长只能看量级。
