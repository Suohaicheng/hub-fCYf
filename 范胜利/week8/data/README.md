# 数据说明

原始数据已随本目录一起交付，放在 `data/afqmc/`：

```
data/afqmc/
├── train.jsonl       34,334 对，带 label（1=匹配 / 0=不匹配），正例 30.8%
├── validation.jsonl   4,316 对，带 label，正例 31.0%
└── test.jsonl         3,861 对，label 全为 -1（无标签，仅用于产出预测）
```

来源：课程 `第八周 匹配任务/week8-文本匹配/code/data/afqmc/`（AFQMC 蚂蚁金服问句匹配数据集）。
本目录里的三份文件与原文件逐字节一致（MD5 已核对）：

| 文件 | 大小 | MD5 |
|---|---|---|
| train.jsonl | 4,357,871 B | `09f3b5cc750a4623ce4afd34d5f5ecc9` |
| validation.jsonl | 547,133 B | `acf259ba226f95f75a327092b82925e3` |
| test.jsonl | 490,697 B | `b3e27c375a48030aa7acb959d5a1812b` |

`src/dataio.py` 的逻辑是：**优先读本目录的 `data/afqmc/`**，只有在本地文件缺失时才回退到课程原始路径，
所以整个项目可以独立拷走运行。

格式（每行一个 JSON）：

```json
{"sentence1": "蚂蚁借呗等额还款可以换成先息后本吗", "sentence2": "借呗有先息到期还本吗", "label": 0}
```

数据体检结果见 `../outputs/report/data_audit.json`：

| 检查项 | 结果 |
|---|---|
| 空文本 | 0 |
| label 缺失 | 0 |
| train 内完全重复句对 | 0 |
| train 与 val 句对重叠 | 0（无泄漏） |
| train 与 val 的 sentence1 交集 | 1.23% |
| 单句长度 | median 12 字，P95 24 字 |
| 句对总长 | 均值 26.7 字，P95 46 字 |

> `test.jsonl` 没有标签，因此本项目的所有指标都在 `validation.jsonl` 上计算，
> `test` 只用于产出 `outputs/runs/*/test_preds.csv`（概率 + 按阈值给出的预测）。
