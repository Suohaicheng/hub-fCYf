# 往期模型说明

本目录包含第 5 周作业训练好的字符级 SFT 模型 `sft_best.pt`，以及一份只保留推理路径的实现 `transformer.py`。

## 文件

| 文件 | 作用 |
|---|---|
| `sft_best.pt` | week5 的 SFT checkpoint（10.99 MB） |
| `transformer.py` | 与训练脚本一致的 4 层字符级 Transformer、chat 模板与生成函数 |
| `runtime.py` | 懒加载、设备选择、线程安全推理、健康检查 |

## checkpoint 关键信息

| 项 | 值 |
|---|---|
| 参数量 | 2,844,288 |
| 层数 / 头数 | 4 / 4 |
| d_model | 192 |
| 最大序列长度 | 160 |
| 字表 | 5,384 |
| 特殊 token | `<pad>=0`、`<|user|>=1`、`<|assistant|>=2`、`<|end|>=3` |
| 预训练 | `pretrain_best.pt`，通用语料 602 万字，4 轮 |
| SFT | 3,000 条指令，8 轮，只在回答段算 loss |
| SHA-256 | `b39b10e804934ddfb0ed546af2f8a668fa3b2d7f8cd61b31ac99955c442dd03a` |

## 推理约定

```text
<|user|>指令<|assistant|>回答<|end|>
```

- 默认贪心解码（`temperature=0`），`rep_penalty=1.3`；
- 单次最多 96 字符，硬上限 256；
- `auto` 设备默认 CPU：这个 2.8M 参数模型在 MPS 上首次生成有 30 秒级启动开销，CPU 单条约 0.1 秒；
- 同一进程内同一 checkpoint 只加载一次，推理加锁。

## 能力边界

该模型是课程作业规模的小模型，不是通用大模型。200 条验证集上的回答段 token 准确率约 3.58%，首字准确率约 3.50%，完全匹配率 0%。它适合作为“模型即工具”的演示组件，不适合承担精确计算、事实问答或工具规划。

项目通过 `calculator`、`knowledge_search` 和输出校验来兜底；详见根目录 `MODEL_CARD.md` 与 `outputs/model_eval.md`。
