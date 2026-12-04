#!/usr/bin/env bash
# 一键跑完：数据报告 → 全矩阵训练 → 跨域评测 → 训练报告
# 用法：bash run_all.sh
set -e
cd "$(dirname "$0")"

PY="D:/sdk/miniconda3/envs/py312/python.exe"

echo "[1/4] 数据报告"
"$PY" experiments/data_report.py

echo "[2/4] 实验矩阵（已完成的自动跳过）"
"$PY" experiments/run_matrix.py

echo "[3/4] 跨域评测"
"$PY" experiments/eval_transfer.py

echo "[4/4] 训练报告"
"$PY" experiments/make_report.py

echo "完成：reports/01_数据报告.md、reports/02_训练报告.md"
