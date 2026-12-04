# experiments/v2 — 补全实验轮

v1（experiments/v1/）已经归档 24 个 run，本目录**不改 v1 一行代码、不覆盖任何 v1 产物**，
只补 v1 缺失的实验维度。交付契约与 v1 相同：一条 run 一个目录，
内含 cmd.txt / MANIFEST.json（含 seed、超参、源码 sha256、产物 sha256）/ stdout.txt / 指标 json。

## 文件

| 文件 | 作用 |
|---|---|
| plan.json | 38 条 run 的计划表（顺序=优先级），字段含 group/dim/before/after/note/timeout |
| runner.py | 执行器（v1 的 runner 原样复用，只加 --deadline：到点不再启动新 run） |
| train_v2.py | BiEncoder 训练，新增：--freeze_backbone/--proj_dim、--loss batch_hard、--loss simcse、--num_train、--init_ckpt |
| analyze.py | 统计分析：阈值全扫曲线、校准(ECE)、混淆矩阵、bootstrap CI、配对显著性、阈值迁移 |
| bench.py | F1 延迟(batch=1, P50/P99)、F2 参数量、F3 两阶段级联(Recall@K/MRR/NDCG)、F4 FAISS 一致性 |
| eval_transfer.py | 跨数据集迁移：目标域重搜阈值 vs 沿用源域阈值，两套口径分开报 |
| analysis_models.json | 分析覆盖哪些 ckpt（label 就是报告里显示的名字） |
| report_gen.py | 把所有产物汇总成 tables.md（报告里的表全由它生成，不手抄） |
| run_night.py | 夜间入口：等到 02:00 再跑，08:00 停止启动新 run |

## 复现

    python experiments/v2/runner.py --plan experiments/v2/plan.json --list
    python experiments/v2/runner.py --only a3-12l-3ep
    python experiments/v2/runner.py --plan experiments/v2/plan.json --all --resume --deadline 08:00
    python experiments/v2/analyze.py --models experiments/v2/analysis_models.json \
        --outdir experiments/v2/runs/analysis --split validation
    python experiments/v2/report_gen.py

## 口径约定（与 v1 对齐，避免混表）

- 训练：AdamW，lr=2e-5（head×5），warmup 10%，batch 32，max_len 64，seed 42（B1 组另跑 123/2024）。
- 评估：AFQMC validation 4,316 条；BiEncoder 输出余弦相似度，**在 val 上按 weighted-F1 搜阈值**；
  CrossEncoder 输出 softmax 概率，同时报 argmax(0.5) 与重搜阈值两套数字。
- analyze 里 BiEncoder 的分数做了 (cos+1)/2 重标，方便和 CrossEncoder 的概率画在同一张校准图上；
  报告同时给出**原始余弦阈值**（threshold_raw_cosine），与 v1 的 0.51/0.57 可直接对照。
- 1 epoch 与 3 epoch 的数字**不放在同一张表**里比较。
