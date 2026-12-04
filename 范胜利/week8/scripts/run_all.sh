#!/usr/bin/env bash
# 一键复现：基线 → 4 个神经模型 → 汇总对比图
# 机器：Intel i9-9880H / 32GB / CPU-only（无 CUDA，MPS 在这代机器上反而更慢，故用 CPU）
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export KMP_DUPLICATE_LIB_OK=TRUE
export TOKENIZERS_PARALLELISM=false
export HF_HOME=$PWD/.hfhome

echo "== 0. 词面基线（同 10000 对训练子集）"
$PY src/baselines.py --train_size 10000

echo "== 1. 表示型 BiEncoder（BERT-base-chinese 前 4 层，单句 32 token）"
$PY src/train.py --arch bi --backbone bert --layers 4 --train_size 10000 --epochs 3 \
    --max_len 32 --bs 32 --threads 5 --run_id bi_bert4L_10k

echo "== 2. 交互型 CrossEncoder（BERT-base-chinese 前 4 层，句对整段 64 token）"
$PY src/train.py --arch cross --backbone bert --layers 4 --train_size 10000 --epochs 3 \
    --max_len 64 --bs 32 --threads 5 --run_id cross_bert4L_10k

echo "== 3. 表示型 BiEncoder（hfl/rbt3 轻量基模 3 层，单句 32 token）"
$PY src/train.py --arch bi --backbone rbt3 --layers 3 --train_size 10000 --epochs 3 \
    --max_len 32 --bs 32 --threads 3 --run_id bi_rbt3_10k

echo "== 4. 交互型 CrossEncoder（hfl/rbt3 轻量基模 3 层，句对整段 64 token）"
$PY src/train.py --arch cross --backbone rbt3 --layers 3 --train_size 10000 --epochs 3 \
    --max_len 64 --bs 32 --threads 3 --run_id cross_rbt3_10k

echo "== 5. 汇总指标表 + 对比图"
$PY src/compare.py

echo "== 6. 阈值交叉验证（无偏估计）+ Bad case + 数据体检"
$PY src/threshold_cv.py -k 5
$PY src/badcases.py --run cross_bert4L_10k --topn 12
$PY src/audit_data.py

echo "== 7. Bi 召回 + Cross 精排流水线验证"
$PY src/rerank_demo.py --topk 5
