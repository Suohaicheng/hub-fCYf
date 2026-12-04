# work/ · 文本匹配练习项目（换数据集 + 多基模对照）

> 在 `code/` 教学工程的基础上重做一遍：**数据换成 LCQMC / BQ，基模换成 3 个，量化对比 BiEncoder 与 CrossEncoder。**
> 目标不是再抄一遍课件代码，而是把「换数据之后结论还成不成立」这件事跑一遍、记下来。

## 1. 和课程原项目的差别

| 维度 | `code/`（课程原项目） | `work/`（本项目） |
|---|---|---|
| 数据 | AFQMC（金融，31:69 不均衡） | **LCQMC（通用口语）+ BQ（银行客服）**，均接近 1:1 |
| 基模 | 只有 bert-base-chinese | **bert-base / macbert / rbt3** 三路对照 |
| 训练入口 | 每个方法一个脚本 | **统一的 `train.py`**，靠参数切换范式与基模 |
| 评测纪律 | val 选点 | val 选点 + **test 只评一次**，阈值不二次搜索 |
| 报告 | 手写 markdown | **脚本自动生成**数据报告与训练报告，结论句随数据动态生成 |
| 额外维度 | 无 | **跨域迁移**（A 训练 → B 评测）与阈值漂移实证 |

## 2. 环境

```bash
conda activate py312          # D:\sdk\miniconda3\envs\py312
python --version              # 3.12.15
```

依赖已具备：torch 2.13.0+cu130、transformers 5.23.0、scikit-learn、matplotlib、tqdm。
显存占用约 2.5 GB（batch 64 / 4 层 BERT），RTX 4070 Laptop 8GB 足够。

## 3. 目录

```
work/
├── config.json               # 数据集、基模、实验矩阵、超参（改这里就能换实验）
├── train.py                  # 单次训练入口
├── common/                   # 公共底座
│   ├── data.py               #   Dataset（双塔 / 拼接）与 DataLoader
│   ├── models.py             #   BiEncoder / CrossEncoder，支持层数截断
│   ├── metrics.py            #   三指标 + 阈值搜索 + 混淆矩阵
│   ├── trainer.py            #   通用训练循环（两种范式共用）
│   └── utils.py              #   配置、路径、JSON、控制台 tee
├── experiments/
│   ├── data_report.py        # 数据探索 → reports/01_数据报告.md
│   ├── run_matrix.py         # 批量训练（断点续跑）
│   ├── eval_transfer.py      # 跨域评测
│   └── make_report.py        # 聚合结果 → reports/02_训练报告.md
├── data/                     # lcqmc/ bq/（train / validation / test），不入库，见下方「数据准备」
├── results/                  # 每个 run 一个 json（含逐 epoch、逐 step 记录）
├── outputs/                  # checkpoints / logs
└── reports/                  # 两份报告 + figures
```

## 4. 怎么跑

**数据准备**（`data/` 不入库，需先从课程包取一次）：

```bash
# 课程包 code/data/ 下已有这三份数据的采样版本，改名后放进来
mkdir -p data/lcqmc data/bq
cp ../code/data/lcqmc/train_sample_30k.jsonl  data/lcqmc/train.jsonl
cp ../code/data/lcqmc/validation.jsonl        data/lcqmc/validation.jsonl
cp ../code/data/lcqmc/test.jsonl              data/lcqmc/test.jsonl
cp ../code/data/bq_corpus/train_sample_10k.jsonl data/bq/train.jsonl
cp ../code/data/bq_corpus/validation.jsonl    data/bq/validation.jsonl
cp ../code/data/bq_corpus/test.jsonl          data/bq/test.jsonl
```

`data/` 共 6 个 jsonl、8.9 MB，改动概率极低，不值得占仓库体积；同目录的 `results/`、`outputs/logs`、`reports/` 已入库，clone 下来即可直接看结论，跑训练才需要补数据。

```bash
# ① 数据报告（几秒）
python experiments/data_report.py

# ② 单次训练：换数据集 / 基模 / 范式都只是换参数
python train.py --dataset lcqmc --arch biencoder --model bert-base
python train.py --dataset bq   --arch crossencoder --model macbert

# ③ 全矩阵（12 个组合，约 1 小时；已完成的自动跳过）
python experiments/run_matrix.py
python experiments/run_matrix.py --only lcqmc --arch biencoder   # 只跑一部分

# ④ 跨域评测 + 汇总报告
python experiments/eval_transfer.py
python experiments/make_report.py
```

快速验证流程是否通（2 分钟）：

```bash
python train.py --dataset lcqmc --arch biencoder --model rbt3 --limit 2000 --epochs 1
```

## 5. 实验矩阵

```
2 数据集（LCQMC 30k / BQ 10k） × 3 基模（bert-base / macbert / rbt3） × 2 范式（Bi / Cross） = 12 次训练
```

| 基模 | 层数 | 选择理由 |
|---|---|---|
| bert-base-chinese | 4（截断） | 通用基线 |
| chinese-macbert-base | 4（截断） | 中文更强的预训练目标，看换权重值不值 |
| rbt3 | 3（原生） | 参数量小 15%，看容量换速度的代价 |

> 层数没有完全对齐（4/4/3）。这是**有意的取舍**：比的是「同样几分钟能训出什么」，不是纯结构消融。
> 想要严格对齐，把 `config.json` 里三个模型的 `num_hidden_layers` 都改成 3 即可。

## 6. 评测口径（比结果更重要）

1. **阈值只在验证集搜**（101 个候选点，取 F1(w) 最高），存进 checkpoint；
2. **测试集只评一次**，沿用验证集的阈值，不再二次搜索；
3. 三个指标同时报：`Acc / F1(weighted) / F1(正例)`；
4. 选 checkpoint 看 **F1(weighted)**，所以 f1_weighted 是「被优化的指标」，`f1_pos` 是「顺带观察的指标」——
   两者差距大的时候，说明模型在靠多数类撑分。

## 7. 产物怎么看

| 文件 | 内容 |
|---|---|
| `reports/01_数据报告.md` | 规模、正负比、句长、正负例 Jaccard 差值、泄漏检查、`max_length` 决策依据 |
| `reports/02_训练报告.md` | 主结果表、基模/范式/数据集三个维度的对比、逐 epoch 明细、域迁移、混淆矩阵、结论 |
| `results/<run_id>.json` | 单次运行全量记录：配置、环境、逐 epoch 指标、逐 step loss、测试集结果 |
| `outputs/logs/<run_id>.log` | 完整控制台输出 |
| `outputs/logs/matrix.log` | 批量训练的调度记录与各步耗时 |

> `outputs/checkpoints/` 存了 12 个权重，约 2 GB。只做对比分析时可以直接删：
> `rm -f outputs/checkpoints/*.pt`——两份报告和 `results/` 里的 json 都不依赖它们。
> （删掉后 `eval_transfer.py` 和单模型加载会跳过，不影响已有结果。）

## 8. 往哪改

- **换数据**：把 `data/` 下按 `train/validation/test.jsonl` 放好，在 `config.json` 的 `datasets` 里登记，加进 `matrix.datasets` 即可；
- **换基模**：在 `config.json` 的 `models` 里加一条（`path` 指向本地目录），加进 `matrix.models`；
- **加消融**：`train.py` 支持 `--layers / --lr / --epochs / --limit`，配合 `--tag` 单独落盘；
- **想复现课件里的「1 epoch 退化」**：`--epochs 1` 跑 CrossEncoder，然后看 `f1_pos` 和 `f1_weighted` 的背离。

## 9. 实测结果（12 组，2026-12-03 跑完，总耗时 48 分钟）

测试集 F1(weighted)：

| 基模 | LCQMC·Bi | LCQMC·Cross | BQ·Bi | BQ·Cross |
|---|---:|---:|---:|---:|
| bert-base-chinese | 0.7552 | 0.8062 | 0.7548 | 0.7735 |
| chinese-macbert-base | **0.7981** | **0.8224** | 0.7582 | 0.7675 |
| rbt3（3 层） | 0.7846 | 0.8086 | **0.7590** | **0.7795** |

三条最值得记的结论：

1. **交互型稳定更准（+0.0246 平均），但 6 组对照全部为正**——代价是每个候选一次前向，文档不能预编码。
2. **换基模的收益高度依赖数据**：macbert 在 LCQMC 上比 bert-base 高 2.95 个点，在 BQ 上反而低 0.13 个点。
3. **域迁移暴露了两种范式的本质差别**：双塔搬过去沿用旧阈值 F1 掉 0.30，但重搜阈值只掉 0.08（排序能力还在，崩的是阈值）；交互型掉 0.34 且 argmax 没有阈值可调，只能重训。

另外 rbt3（原生 3 层 / 38.5M）平均分高于 bert-base（12 层截断到 4 层 / 45.6M），说明「保留前 N 层」会损失预训练表示，原生小模型在同等预算下更协调。

完整数据见 [`reports/02_训练报告.md`](reports/02_训练报告.md)。
