# 第八周作业：一键训练与报告

在 Git Bash 中进入 `week08/code`，执行：

```bash
cd /e/project/py-project/badou/nlp-study/王振飞/week08/code
bash experiment/run.sh
```

默认使用本机 `D:\miniconda3\envs\py312\python.exe` 和 `week07/code/pretrain_models/bert-base-chinese`。如需自定义，可以在命令前设置环境变量：

```bash
PYTHON_BIN=/d/miniconda3/envs/py312/python.exe \
BERT_PATH=/e/你的模型目录/bert-base-chinese \
bash experiment/run.sh
```

脚本依次完成：准备两个各 1 万条的训练集；在 BQ、LCQMC 上分别训练 BiEncoder 和 CrossEncoder（4 层 BERT、3 轮、批大小 16、种子 42）；分别在对应测试集评估；自动生成 `experiment/实验报告.md`。仅在验证集选择模型和 BiEncoder 阈值。训练日志和评测结果在 `outputs/logs`，权重在 `outputs/checkpoints`。如中途停止，重新运行会从头开始并覆盖同名结果。

代码运行需要 PyTorch、transformers、scikit-learn、numpy、matplotlib、tqdm 等。请确认可用磁盘空间和 GPU 显存；脚本会运行四组训练，耗时取决于机器。老师已有 AFQMC 结果使用不同数据划分，不能与本实验直接排名。
