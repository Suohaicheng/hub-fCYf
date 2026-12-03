# 实验结果（make_report.py 自动生成）

> 指标口径：Acc / F1(weighted) / F1(正例)；阈值在 LCQMC val 上标定，Bi 用余弦阈值、Cross 用 argmax(0.5)。
> Cross 若同样用「val 标定阈值」迁移（与 Bi 完全对称），见 [docs/THRESHOLD_TRANSFER.md](docs/THRESHOLD_TRANSFER.md)。

## 表 1 · 训练域（LCQMC）

| 方法 | 基模 | 参数量 | 训练耗时 | 阈值 | val Acc | val F1(w) | test Acc | test F1(w) | test F1(+) | test AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bi·BERT·Cos | bert-base-chinese | 45.6M | 6 min | 0.834 | 0.7359 | 0.7346 | 0.7654 | 0.7593 | 0.7977 | 0.8896 |
| Bi·RoBERTa·Cos | hfl/chinese-roberta-wwm-ext | 45.6M | 5 min | 0.897 | 0.7560 | 0.7559 | 0.8024 | 0.8007 | 0.8193 | 0.9019 |
| Bi·MacBERT·Cos | hfl/chinese-macbert-base | 45.6M | 5 min | 0.856 | 0.7495 | 0.7486 | 0.7814 | 0.7770 | 0.8083 | 0.9011 |
| Bi·BERT·Trip | bert-base-chinese | 45.6M | 4 min | 0.904 | 0.7104 | 0.7088 | 0.7818 | 0.7810 | 0.7684 | 0.8649 |
| Cross·BERT | bert-base-chinese | 45.6M | 5 min | argmax | 0.7898 | 0.7892 | 0.8099 | 0.8065 | 0.8323 | 0.9314 |
| Cross·RoBERTa | hfl/chinese-roberta-wwm-ext | 45.6M | 5 min | argmax | 0.7969 | 0.7961 | 0.8139 | 0.8108 | 0.8350 | 0.9327 |
| Cross·MacBERT | hfl/chinese-macbert-base | 45.6M | 5 min | argmax | 0.8035 | 0.8029 | 0.8203 | 0.8178 | 0.8393 | 0.9349 |
| BM25 | — | — | — | 37.591 | 0.7018 | 0.7016 | 0.6709 | 0.6670 | 0.6310 | 0.7469 |
| Jaccard | — | — | — | 0.460 | 0.6386 | 0.6374 | 0.6845 | 0.6830 | 0.6615 | 0.7533 |

## 表 2 · 域外评测：冻结阈值 vs 重新标定

| 方法 | 数据 | 冻结阈值 F1(w) | 冻结 F1(+) | 重标阈值 | 重标 F1(w) | 重标 F1(+) | 阈值漂移 |
|---|---|---:|---:|---:|---:|---:|---:|
| Bi·BERT·Cos | BQ val（域外） | 0.4634 | 0.2435 | 0.404 | 0.6495 | 0.6646 | -0.430 |
| Bi·BERT·Cos | AFQMC val（域外） | 0.6166 | 0.3084 | 0.854 | 0.6200 | 0.2784 | +0.020 |
| Bi·RoBERTa·Cos | BQ val（域外） | 0.4358 | 0.1923 | 0.548 | 0.6545 | 0.6542 | -0.349 |
| Bi·RoBERTa·Cos | AFQMC val（域外） | 0.6050 | 0.1900 | 0.846 | 0.6254 | 0.3188 | -0.051 |
| Bi·MacBERT·Cos | BQ val（域外） | 0.4966 | 0.3054 | 0.562 | 0.6511 | 0.6418 | -0.294 |
| Bi·MacBERT·Cos | AFQMC val（域外） | 0.6211 | 0.2892 | 0.848 | 0.6241 | 0.3107 | -0.008 |
| Bi·BERT·Trip | BQ val（域外） | 0.3468 | 0.0287 | 0.550 | 0.6681 | 0.6687 | -0.354 |
| Bi·BERT·Trip | AFQMC val（域外） | 0.5765 | 0.0494 | 0.789 | 0.6274 | 0.3571 | -0.115 |
| Cross·BERT | BQ val（域外） | 0.4649 | 0.2432 | 0.015 | 0.6838 | 0.6878 | -0.485 |
| Cross·BERT | AFQMC val（域外） | 0.6232 | 0.3084 | 0.400 | 0.6305 | 0.3565 | -0.100 |
| Cross·RoBERTa | BQ val（域外） | 0.4467 | 0.2111 | 0.015 | 0.6608 | 0.6664 | -0.485 |
| Cross·RoBERTa | AFQMC val（域外） | 0.6264 | 0.2505 | 0.290 | 0.6357 | 0.3366 | -0.210 |
| Cross·MacBERT | BQ val（域外） | 0.4484 | 0.2135 | 0.015 | 0.6754 | 0.6697 | -0.485 |
| Cross·MacBERT | AFQMC val（域外） | 0.6338 | 0.2811 | 0.210 | 0.6465 | 0.4261 | -0.290 |
| BM25 | BQ val（域外） | 0.4058 | 0.1383 | 9.408 | 0.6615 | 0.6553 | -28.183 |
| BM25 | AFQMC val（域外） | 0.6090 | 0.2267 | 32.375 | 0.6163 | 0.3240 | -5.216 |
| Jaccard | BQ val（域外） | 0.3571 | 0.0481 | 0.081 | 0.6703 | 0.6623 | -0.379 |
| Jaccard | AFQMC val（域外） | 0.5780 | 0.0511 | 0.251 | 0.6134 | 0.2997 | -0.209 |

## 表 3 · 各模型的阈值漂移（重标最优阈值）

| 方法 | LCQMC val | LCQMC test | BQ val（域外） | AFQMC val（域外） |
|---|---:|---:|---:|---:|
| Bi·BERT·Cos | 0.834 | 0.945 | 0.404 | 0.854 |
| Bi·RoBERTa·Cos | 0.897 | 0.942 | 0.548 | 0.846 |
| Bi·MacBERT·Cos | 0.856 | 0.951 | 0.562 | 0.848 |
| Bi·BERT·Trip | 0.904 | 0.895 | 0.550 | 0.789 |
| Cross·BERT | 0.655 | 0.875 | 0.015 | 0.400 |
| Cross·RoBERTa | 0.615 | 0.834 | 0.015 | 0.290 |
| Cross·MacBERT | 0.674 | 0.874 | 0.015 | 0.210 |
| BM25 | 37.591 | 32.996 | 9.408 | 32.375 |
| Jaccard | 0.460 | 0.414 | 0.081 | 0.251 |

## 图

![训练曲线（每 epoch 在 LCQMC val 上重标阈值）](outputs/figures/training_curves.png)

![LCQMC test 三指标对比](outputs/figures/in_domain_test.png)

![最优 Bi / Cross 的正负分数分布](outputs/figures/score_distribution.png)

![阈值漂移热力图](outputs/figures/threshold_drift.png)

![F1(w) 随阈值变化](outputs/figures/threshold_curve.png)

![换基模的收益](outputs/figures/base_model_effect.png)

