# 实验日志（make_report.py 自动生成）

## 环境

- Python 3.12 · PyTorch 2.14.1 · Apple M1 Pro / MPS
- 数据：LCQMC 30k 训练 / 8.8k val / 12.5k test；BQ 8.6k、AFQMC 4.3k 只做域外评测
- 统一超参：4 层 BERT、2 epochs、batch 64、lr 3e-5、warmup 10%、seed 42（算力取舍）
- 动态 padding（batch 内最长）+ 一次性 tokenize；MPS 上关闭梯度裁剪（逐参数裁剪极慢，2e-5 也不需要）

## 每个 run 的逐 epoch 指标

### Bi·BERT·Cos

- 基模：bert-base-chinese · 层数 4 · 损失 cosine · 参数 45.6M
- | epoch | train_loss | val Acc | val F1(w) | val F1(+) | 阈值 | 耗时 |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 0.2406 | 0.7314 | 0.7306 | 0.7458 | 0.862 | 166s |
  | 2 | 0.1926 | 0.7359 | 0.7346 | 0.7529 | 0.834 | 166s |

  总训练 5.5 min；最优 epoch 2；最优 weighted_f1 = 0.734589

### Bi·RoBERTa·Cos

- 基模：hfl/chinese-roberta-wwm-ext · 层数 4 · 损失 cosine · 参数 45.6M
- | epoch | train_loss | val Acc | val F1(w) | val F1(+) | 阈值 | 耗时 |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 0.2394 | 0.7495 | 0.7495 | 0.7519 | 0.903 | 162s |
  | 2 | 0.1921 | 0.7560 | 0.7559 | 0.7585 | 0.897 | 163s |

  总训练 5.4 min；最优 epoch 2；最优 weighted_f1 = 0.755937

### Bi·MacBERT·Cos

- 基模：hfl/chinese-macbert-base · 层数 4 · 损失 cosine · 参数 45.6M
- | epoch | train_loss | val Acc | val F1(w) | val F1(+) | 阈值 | 耗时 |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 0.2393 | 0.7422 | 0.7414 | 0.7560 | 0.871 | 155s |
  | 2 | 0.1920 | 0.7495 | 0.7486 | 0.7639 | 0.856 | 148s |

  总训练 5.1 min；最优 epoch 2；最优 weighted_f1 = 0.748556

### Bi·BERT·Trip

- 基模：bert-base-chinese · 层数 4 · 损失 triplet · 参数 45.6M
- | epoch | train_loss | val Acc | val F1(w) | val F1(+) | 阈值 | 耗时 |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 0.0187 | 0.7018 | 0.7007 | 0.6829 | 0.907 | 131s |
  | 2 | 0.0053 | 0.7104 | 0.7088 | 0.6870 | 0.904 | 123s |

  总训练 4.2 min；最优 epoch 2；最优 weighted_f1 = 0.708769

### Cross·BERT

- 基模：bert-base-chinese · 层数 4 · 损失 cross_entropy · 参数 45.6M
- | epoch | train_loss | val Acc | val F1(w) | val F1(+) | 阈值 | 耗时 |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 0.3749 | 0.7714 | 0.7697 | 0.7898 | argmax | 162s |
  | 2 | 0.2339 | 0.7898 | 0.7892 | 0.8006 | argmax | 151s |

  总训练 5.2 min；最优 epoch 2；最优 weighted_f1 = 0.789201

### Cross·RoBERTa

- 基模：hfl/chinese-roberta-wwm-ext · 层数 4 · 损失 cross_entropy · 参数 45.6M
- | epoch | train_loss | val Acc | val F1(w) | val F1(+) | 阈值 | 耗时 |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 0.3890 | 0.7786 | 0.7769 | 0.7964 | argmax | 156s |
  | 2 | 0.2292 | 0.7969 | 0.7961 | 0.8087 | argmax | 137s |

  总训练 4.9 min；最优 epoch 2；最优 weighted_f1 = 0.796083

### Cross·MacBERT

- 基模：hfl/chinese-macbert-base · 层数 4 · 损失 cross_entropy · 参数 45.6M
- | epoch | train_loss | val Acc | val F1(w) | val F1(+) | 阈值 | 耗时 |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 0.3512 | 0.7841 | 0.7820 | 0.8036 | argmax | 147s |
  | 2 | 0.2229 | 0.8035 | 0.8029 | 0.8131 | argmax | 137s |

  总训练 4.7 min；最优 epoch 2；最优 weighted_f1 = 0.802932

