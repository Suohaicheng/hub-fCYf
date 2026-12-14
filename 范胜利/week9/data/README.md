# 数据说明

`sft_val.jsonl` 来自第 5 周作业的 SFT 验证集（200 条），本项目中**只用于评测**，不参与任何训练。

字段：

| 字段 | 含义 |
|---|---|
| `instruction` | 中文指令 |
| `output` | 参考回答 |

用途：

1. `scripts/evaluate.py` 计算回答段 token 准确率、首字准确率、loss / PPL；
2. 抽样计算贪心生成的完全匹配率；
3. 报告中的生成样例。

校验：

```text
a375cea9883b2ad1101fa04a669ad78f4884742c86d822068ab7f5a8befd6742  data/sft_val.jsonl
```

原始训练集 3000 条仍保留在第 5 周目录 `week5/sft_train/sft_train.jsonl`，本项目没有复制，避免把训练数据混入交付物。
