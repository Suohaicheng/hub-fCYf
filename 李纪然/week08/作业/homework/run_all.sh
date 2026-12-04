#!/usr/bin/env bash
# 一键复现本次作业的全部实验（M1 Pro / MPS 约 45 分钟）
#
#   bash run_all.sh
# 想改运行环境：PY=/path/to/python bash run_all.sh
#
# 顺序设计：Bi / Cross 交替跑。每组训完立刻评测，
# 这样即使中途打断，也已经有一份完整、可引用的结果（不会「训完没评」）。
set -euo pipefail
cd "$(dirname "$0")"

# 找一个装了 torch + transformers 的解释器（默认 python 可能没有）
PY="${PY:-}"
if [ -z "$PY" ]; then
  for c in python python3 /opt/anaconda3/envs/py312/bin/python "$HOME/anaconda3/envs/py312/bin/python"; do
    if "$c" -c "import torch, transformers" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
[ -n "$PY" ] || { echo "找不到装了 torch+transformers 的 python，请用 PY=... 指定"; exit 1; }
echo "使用解释器: $PY"
"$PY" -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| mps', torch.backends.mps.is_available())"

mkdir -p outputs/{checkpoints,logs,results,figures}

eval_run () { "$PY" evaluate.py --ckpt "outputs/checkpoints/$1_best.pt"; }

# 0) 词面基线（秒级，定锚）
"$PY" baselines.py

# 1) BERT 基模：Bi + Cross
"$PY" train_biencoder.py    --model bert --loss cosine --epochs 2 --layers 4 --batch_size 64 --lr 3e-5
  eval_run bi_bert_cosine
"$PY" train_crossencoder.py --model bert           --epochs 2 --layers 4 --batch_size 64 --lr 3e-5
  eval_run cross_bert

# 2) RoBERTa-wwm-ext 基模：Bi + Cross
"$PY" train_biencoder.py    --model roberta --loss cosine --epochs 2 --layers 4 --batch_size 64 --lr 3e-5
  eval_run bi_roberta_cosine
"$PY" train_crossencoder.py --model roberta           --epochs 2 --layers 4 --batch_size 64 --lr 3e-5
  eval_run cross_roberta

# 3) MacBERT 基模：Bi + Cross
"$PY" train_biencoder.py    --model macbert --loss cosine --epochs 2 --layers 4 --batch_size 64 --lr 3e-5
  eval_run bi_macbert_cosine
"$PY" train_crossencoder.py --model macbert           --epochs 2 --layers 4 --batch_size 64 --lr 3e-5
  eval_run cross_macbert

# 4) 损失函数消融：同一基模，Cosine vs Triplet
"$PY" train_biencoder.py --model bert --loss triplet --epochs 2 --layers 4 --batch_size 64 --lr 3e-5
  eval_run bi_bert_triplet

# 5) 汇总：表格 + 图 + badcase
"$PY" make_report.py
"$PY" badcases.py --run bi_bert_cosine --run cross_bert --run bi_roberta_cosine --run cross_macbert
"$PY" threshold_transfer.py
"$PY" benchmark_latency.py

echo "全部完成：outputs/results/ · outputs/figures/ · RESULTS.md · docs/BADCASES.md"
