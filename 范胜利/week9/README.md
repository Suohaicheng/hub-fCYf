# week9 · 把旧模型放进工具箱

> 第 5 周训练好的字符级 SFT 小模型，不再被要求“什么都会”，而是成为 Agent 工具箱里的一个 `local_lm` 工具；精确计算交给计算器，事实依据交给知识库，规划与校验由 Agent 负责。

[![Python](https://img.shields.io/badge/python-3.9--3.12-3776AB?logo=python&logoColor=white)](#快速开始)
[![PyTorch](https://img.shields.io/badge/pytorch-2.2.2-EE4C2C?logo=pytorch&logoColor=white)](#快速开始)
[![Tests](https://img.shields.io/badge/tests-32%20passed-5EE0B5)](#测试)

## 1. 这个项目做了什么

一个可离线运行、可观测、可扩展的 **工具型 Agent**：

- **模型即工具**：把 `week5/sft_best.pt` 封装成带 JSON schema 的 `local_lm` 工具，由 Agent 决定何时调用；
- **规划—行动—观察—再规划**：显式状态机 + 工具注册表 + 轨迹记录，不是一次模型调用；
- **可靠性优先**：`calculator` 用 AST 白名单精确计算，`knowledge_search` 用 BM25 给出处，模型输出经过一致性校验，不一致就隐藏；
- **双规划器**：默认规则规划器离线可复现；配置 OpenAI 兼容接口后，可换成大模型规划器，工具协议不变；
- **三种入口**：CLI、交互式终端、零依赖 Web 控制台（`http.server` + 原生 JS）。

### 一眼看懂的结果

| 指标 | 结果 |
|---|---|
| 往期模型参数量 | **2,844,288**（10.99 MB checkpoint，4 层 / d_model=192） |
| 模型单独回答 5 个演示问题 | **0 / 5** |
| 同一批问题交给 Agent | **5 / 5** |
| Agent 单元测试 | **32 passed** |
| 模型单条生成延迟（CPU，≤64 字） | **P50 79 ms / P95 197 ms** |

> “模型单独回答”不是让模型调用工具，而是直接把问题喂给 `local_lm`。结果说明：这个作业规模的模型不足以独立完成精确计算和事实问答，但作为工具被编排后可以稳定交付。详见 [outputs/model_eval.md](outputs/model_eval.md)。

## 2. 快速开始

要求 Python 3.9–3.12。模型推理需要 PyTorch；其它功能只用标准库。

```bash
cd week9
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 单次提问（等价入口：python main.py "…"）
python -m agent "计算 23、45、67、89、12 的平均数和标准差"

# 交互模式
python -m agent -i

# Web 控制台（浏览器打开 http://127.0.0.1:8765）
python -m agent.web --port 8765
```

如果机器上已有 PyTorch 环境，直接用它即可（本项目在 Python 3.12 + torch 2.2.2 上验证）：

```bash
/opt/anaconda3/envs/py312/bin/python -m agent "介绍一下杭州"
/opt/anaconda3/envs/py312/bin/python -m agent.web --port 8765
```

其它命令：

```bash
python -m unittest discover -s tests -v   # 32 个测试
python scripts/evaluate.py                 # 重新生成 outputs/model_eval.{json,md}
python -m agent --health                   # 查看模型/工具/规划器状态
python -m agent --list-tools               # 查看工具 JSON schema
```

> 没有 PyTorch 时，计算器、文本统计、知识库和 Agent 循环仍可正常工作，只有 `local_lm` 会返回“模型暂不可用”的可读错误。

## 3. 架构

```text
                          ┌──────────────────────────────┐
用户问题 ────────────────►│          Agent.run()         │
                          │                              │
                          │  AgentState                  │
                          │   ├─ steps / observations    │
                          │   └─ attempted tools         │
                          │            │                 │
                          │            ▼                 │
                          │      Planner.next()          │
                          │    ┌───────┴────────┐        │
                          │    │ RulePlanner    │        │
                          │    │ RemotePlanner  │（可选）│
                          │    └───────┬────────┘        │
                          │            │ Decision        │
                          │            ▼                 │
                          │      ToolRegistry            │
                          │   ┌────────┼────────┐        │
                          │   ▼        ▼        ▼        │
                          │ local_lm calculator text_stats│
                          │            │                 │
                          │            ▼                 │
                          │     knowledge_search         │
                          │            │                 │
                          │            ▼                 │
                          │      Verifier（一致性校验）   │
                          └────────────┬─────────────────┘
                                       ▼
                                  最终回答 + 轨迹
```

### 一次运行的完整闭环

1. **分析意图**：规则规划器识别计算、统计、知识检索、开放生成；`local_lm` 只负责生成，不负责决定“要不要算”；
2. **选择工具**：生成结构化参数，例如 `{"expression": "avg(23,45,...)"}`，由注册表校验必填参数；
3. **执行与观察**：工具异常被转换为可读 observation，不会击穿 Agent 循环；
4. **继续或收尾**：缺什么补什么；同一工具不重复调用；达到步数上限强制收尾；
5. **校验与回答**：精确数字直接采用计算器结果；模型内容与知识库/计算结果做关键词核对，不一致则隐藏并说明原因。

### 工具清单

| 工具 | 作用 | 关键设计 |
|---|---|---|
| `local_lm` | 调用 week5 SFT 小模型 | 懒加载、单例、CPU 优先、空回答/复读重试、结果标注“能力有限” |
| `calculator` | 四则运算、平均数、标准差、方差、折扣、百分比 | AST 白名单，不用 `eval`；禁止任意函数/属性；多表达式一次返回 |
| `text_stats` | 字数、中文字符、英文词、句子、高频字 | 纯标准库；区分总字符 / 去空白 / 中文 |
| `knowledge_search` | 本地知识库检索 | BM25 + 中文 bigram；标题加权；相对分数截断；返回 `[K1]` 引用 |

每个工具都实现 `ToolSpec`（名称、描述、JSON 参数、返回值）和 `_run()`；新增工具只需实现一个类并注册：

```python
class WeatherTool(Tool):
    @property
    def spec(self): ...
    def _run(self, city: str): ...

agent.tools.register(WeatherTool())
```

## 4. 演示

### 4.1 多步精确计算

```text
$ python -m agent "计算 23、45、67、89、12 的平均数和标准差"

[1] calculator  识别到数学计算，先交给精确计算器：avg(23, 45, 67, 89, 12)
    ✓ 0.2ms  avg(...) = 47.2；std(...) = 28.1737

Agent > **计算结果**
- `avg(23, 45, 67, 89, 12)` = **47.2**
- `std(23, 45, 67, 89, 12)` = **28.1737**
```

### 4.2 知识库 + 模型校验

```text
$ python -m agent "介绍一下杭州"

[1] knowledge_search  这是需要依据的知识型问题，先检索本地知识库
[2] local_lm          需要语言生成，调用第 5 周训练好的 SFT 小模型

Agent > **知识库依据**
- [K1]《杭州城市介绍》：杭州是浙江省省会，位于中国东南沿海……
**模型输出校验**
`local_lm` 的回答与工具结果/知识库资料不一致，已自动隐藏，避免把幻觉写进最终答案。
```

这一步是本项目最重要的设计：**模型被调用，但模型不拥有最终解释权**。当它开始编造“北京的高铁塔”时，校验器会把这段内容拦在最终答案之外，同时保留知识库原文与出处。

### 4.3 Web 控制台

`python -m agent.web --port 8765` 打开后可以看到：

- 左侧：模型状态、参数量、字表、工具列表、示例问题；
- 中间：对话流；
- 每条回答下方：可展开的 `规划 → 工具 → 参数 → 观察 → 耗时` 轨迹。

前端零构建、零外部资源，只用标准库 HTTP 服务 + 原生 JavaScript。

## 5. 评测

评测脚本：`scripts/evaluate.py`。验证集是 week5 的 200 条 SFT 验证样本（只用于评测）。

### 5.1 模型指标

| 指标 | 数值 |
|---|---:|
| 回答段 token 准确率 | 3.58% |
| 第一个回答字准确率 | 3.50% |
| 回答段 loss | 8.1616 |
| PPL | 3503.88 |
| 贪心生成完全匹配率（30 条） | 0.00% |
| 单条生成延迟 P50 / P95 | 79.0 / 196.5 ms |

这些数字并不好看，但它们是真实的：2.8M 参数、3,000 条 SFT 数据，模型只学到了部分格式与局部搭配，不能可靠地产生事实或做多步推理。项目没有掩盖这一点，而是把“不可靠”转化为系统设计约束。

### 5.2 模型单独 vs Agent

| # | 问题 | 模型单独 | Agent | 使用工具 |
|---:|---|:---:|:---:|---|
| 1 | 计算平均数 + 标准差 | ❌ | ✅ | `calculator` |
| 2 | 统计一段话的字数 | ❌ | ✅ | `text_stats` |
| 3 | 介绍一下杭州 | ❌ | ✅ | `knowledge_search → local_lm` |
| 4 | 解释 NLP | ❌ | ✅ | `knowledge_search → local_lm` |
| 5 | 200 打 8 折并说明 | ❌ | ✅ | `calculator → local_lm` |

完整结果见 [outputs/model_eval.md](outputs/model_eval.md)，原始数据见 [outputs/model_eval.json](outputs/model_eval.json)。

## 6. 目录

```text
week9/
├── agent/
│   ├── core.py              # Agent 循环、状态、轨迹、回答编排
│   ├── planner.py           # RulePlanner / RemotePlanner / AutoPlanner
│   ├── factory.py           # 组装工具与规划器、健康检查
│   ├── cli.py               # CLI 与交互模式
│   ├── web.py               # 标准库 Web 服务
│   ├── static/index.html    # Web 控制台（原生 JS/CSS）
│   ├── tools/
│   │   ├── base.py          # Tool / ToolSpec / ToolResult / Registry
│   │   ├── calculator.py    # 安全计算器 + 中文算术抽取
│   │   ├── text_stats.py    # 文本统计
│   │   ├── knowledge.py     # BM25 知识库
│   │   └── local_lm.py      # 往期模型工具包装
│   ├── model/
│   │   ├── sft_best.pt      # week5 checkpoint（10.99 MB）
│   │   ├── transformer.py   # 与训练脚本一致的模型/生成
│   │   └── runtime.py       # 懒加载、设备、单例、健康检查
│   └── knowledge/docs.jsonl # 14 条本地知识
├── data/sft_val.jsonl       # 200 条验证样本（仅评测）
├── tests/                   # 32 个 unittest
├── scripts/evaluate.py      # 模型 + Agent 评测
├── outputs/model_eval.*     # 评测结果
├── main.py                  # 兼容入口：python main.py "…"
├── README.md
├── REPORT.md                # 作业报告：方法、实验、分析
├── MODEL_CARD.md            # 模型卡与能力边界
├── requirements.txt
└── Makefile
```

## 7. 配置

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `AGENT_TORCH_THREADS` | `4` | CPU 推理线程数 |
| `AGENT_LLM_BASE_URL` | 空 | OpenAI 兼容接口，如 `http://127.0.0.1:11434/v1` |
| `AGENT_LLM_API_KEY` | 空 | 远程规划器 Key；本地 Ollama 可不填 |
| `AGENT_LLM_MODEL` | `gpt-4o-mini` | 远程规划器模型名 |
| `NO_COLOR` | 空 | 设置后 CLI 不用 ANSI 颜色 |

设备选择：

```bash
python -m agent "介绍一下杭州" --device cpu   # 推荐：小模型 CPU 更快
python -m agent "介绍一下杭州" --device mps   # Apple Silicon；首次有 30s 级启动开销
python -m agent "介绍一下杭州" --device cuda
```

远程规划器：

```bash
export AGENT_LLM_BASE_URL="https://api.openai.com/v1"
export AGENT_LLM_API_KEY="sk-..."
export AGENT_LLM_MODEL="gpt-4o-mini"
python -m agent --planner remote "计算 12 和 35 的平均数，并解释"
```

远程规划器只负责“下一步做什么”，所有工具与校验逻辑不变；接口异常时自动回退到规则规划器。

## 8. 设计取舍

1. **为什么不让 2.8M 模型直接做规划？** 它没有学过 JSON tool call，强行让它输出结构化动作只会放大错误。项目把“规划”和“生成”拆开：规则规划器保证离线可复现，远程规划器作为可选增强，模型只做语言生成。
2. **为什么默认规则规划器？** 作业环境可能没有 API Key，也可能没有网络；规则规划器让项目开箱即用，同时把 Agent 循环、工具协议、校验链路完整展示出来。
3. **为什么模型输出要校验？** 小模型会编造事实。与其在 README 里写“效果有限”，不如让系统在运行时识别并隐藏不一致内容，这是 Agent 工程的一部分。
4. **为什么用 BM25 而不是向量库？** 知识库只有 14 条，BM25 零依赖、可解释、毫秒级；向量检索在这个规模上没有收益。
5. **为什么 Web 不用框架？** 避免额外依赖与构建步骤，`python -m agent.web` 即可运行；前端只依赖浏览器。

## 9. 局限与下一步

- **单轮**：当前每次 `Agent.run()` 独立，没有跨轮对话记忆；可在 `AgentState` 外增加 `Session`，把历史作为规划上下文；
- **规则规划覆盖有限**：复杂复合任务、指代、追问需要远程大模型规划器；
- **模型能力弱**：2.8M 参数、3,000 条 SFT 是课程作业规模；要提升开放问答质量，需要更大基座、更多数据或 LoRA；
- **知识库小**：14 条文档只用于演示检索链路，不是通用知识库；
- **无流式输出**：当前先完成工具调用再返回；Web 可扩展 SSE 逐段显示。

## 10. 来源与校验

- 模型：`/Users/fvictory/Desktop/hub-fCYf/范胜利/week5/sft_best.pt`（第 5 周作业）
- checkpoint SHA-256：`b39b10e804934ddfb0ed546af2f8a668fa3b2d7f8cd61b31ac99955c442dd03a`
- 验证集：`week5/sft_train/sft_val.jsonl`，200 条
- 验证集 SHA-256：`a375cea9883b2ad1101fa04a669ad78f4884742c86d822068ab7f5a8befd6742`

模型训练细节与能力边界见 [MODEL_CARD.md](MODEL_CARD.md)，完整实验分析见 [REPORT.md](REPORT.md)。
