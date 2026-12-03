#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# 可以在运行前通过环境变量覆盖：
#   PYTHON_BIN=/d/miniconda3/envs/py312/python.exe
#   BERT_PATH=/e/models/bert-base-chinese
DEFAULT_PYTHON="/d/miniconda3/envs/py312/python.exe"
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_PYTHON}"
BERT_PATH="${BERT_PATH:-../../week07/code/pretrain_models/bert-base-chinese}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "错误：找不到 Python。请设置 PYTHON_BIN，例如：" >&2
    echo "PYTHON_BIN=/d/miniconda3/envs/py312/python.exe bash experiment/run.sh" >&2
    exit 1
  fi
fi

if [[ ! -f "$BERT_PATH/config.json" ]]; then
  echo "错误：BERT 模型目录无效：$BERT_PATH" >&2
  echo "请设置 BERT_PATH，例如：" >&2
  echo "BERT_PATH=/e/models/bert-base-chinese bash experiment/run.sh" >&2
  exit 1
fi

export PYTHONUTF8=1

echo "Python: $PYTHON_BIN"
echo "BERT:   $BERT_PATH"
echo "准备实验数据……"
"$PYTHON_BIN" experiment/prepare.py

for dataset in bq_corpus lcqmc; do
  data_dir="experiment/data/$dataset"

  echo "[$dataset] 训练 BiEncoder……"
  "$PYTHON_BIN" biencoder/train.py \
    --bert_path "$BERT_PATH" \
    --data_dir "$data_dir" \
    --tag "$dataset" \
    --epochs 3 \
    --num_hidden_layers 4 \
    --batch_size 16 \
    --seed 42

  echo "[$dataset] 评估 BiEncoder……"
  "$PYTHON_BIN" biencoder/evaluate.py \
    --bert_path "$BERT_PATH" \
    --data_dir "$data_dir" \
    --tag "${dataset}_test" \
    --ckpt "outputs/checkpoints/biencoder_cosine_${dataset}_best.pt" \
    --split test \
    --batch_size 32

  echo "[$dataset] 训练 CrossEncoder……"
  "$PYTHON_BIN" crossencoder/train.py \
    --bert_path "$BERT_PATH" \
    --data_dir "$data_dir" \
    --tag "$dataset" \
    --epochs 3 \
    --num_hidden_layers 4 \
    --batch_size 16 \
    --seed 42

  echo "[$dataset] 评估 CrossEncoder……"
  "$PYTHON_BIN" crossencoder/evaluate.py \
    --bert_path "$BERT_PATH" \
    --data_dir "$data_dir" \
    --tag "${dataset}_test" \
    --ckpt "outputs/checkpoints/crossencoder_${dataset}_best.pt" \
    --split test \
    --batch_size 32
done

echo "生成实验报告……"
"$PYTHON_BIN" experiment/report.py

echo
echo "全部完成。"
echo "实验报告：experiment/实验报告.md"
echo "训练日志：outputs/logs/"
echo "模型权重：outputs/checkpoints/"
