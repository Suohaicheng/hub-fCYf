# 当前验证记录（2026-12-07）

## 已实测

| 检查 | 结果 |
|---|---|
| Function Calling → `get_event_schema` | 通过；真实进程内工具调用 |
| CLI → `schema --event-type 股份回购` | 通过；真实子进程调用 |
| MCP → `get_event_schema` | 通过；真实 stdio MCP 调用 |
| week07 BERT Linear → 解除质押公告 | 加载现有 checkpoint 成功；返回“解除质押”事件、触发词和四个论元，`warnings=[]` |
| 网页 `/` 与 `/api/health` | HTTP 200；正确显示当前未配置 LLM API Key |
| 网页 `/api/run` 无 Key 情况 | SSE 返回明确错误并结束，不会让页面一直等待 |
| Python 语法检查 | `compileall` 通过 |

上述传输自检使用脚本模型，只验证 Harness 与工具接入；不能当作大模型工具选择准确率。BERT 单例只是推理通路检查，不能当作整体抽取 F1。

## 待运行的端到端实验

`eval/cases.json` 有 12 道固定题，`eval/run_eval.py` 会对 Function Calling、CLI、MCP 和无工具对照组运行真实模型，并输出逐题 JSON 轨迹、汇总表及人工复核清单。

当前 `.env` 已配置模型密钥；尚未运行全部 12 题，所以没有生成正式端到端分数。在 `codeV2` 目录执行：

```powershell
python eval/run_eval.py
```

评测报告中的“工具选择正确”只检查是否调用预期工具；答案的事件类型、论元、证据和是否臆造仍需核对逐题轨迹。不要把它写成“事实正确率”。

## 2026-12-08 MCP 故障复查

复现了 MCP 能发现工具并收到 `extract_events`，但调用在首次导入第 7 周推理模块时停在 NumPy/SciPy 原生扩展初始化，导致网页只显示“正在执行”。已在 MCP 子进程启动事件循环前导入推理模块，并把抽取调用放到后台线程；客户端补充 120 秒超时反馈。

修复后，`eval/transport_selftest.py` 的三条传输路径及 MCP → 真实 BERT 抽取全部通过。另使用已配置的模型完成一次 MCP 端到端问答，并通过运行中的网页服务 `/api/run` 收到 `start → model → tool_start → step → model → final → end` 全套事件。这是单题通路验证，仍非 12 题正式测评结果。

## 2026-12-08 结构重构后的检查

业务工具已拆到 `agent_app/tools/`，三种接入方式已拆到 `agent_app/modes/`；共享循环仍在 `agent_app/harness.py`。重构后通过 Python 语法检查、`eval/harness_selftest.py`、Function Calling 与 CLI 的脚本模型单题通路，以及 CLI 的 schema、检索、文本比较调用。

进一步检查发现：先前缺少依赖的是误用的 `E:\project\py-project\badou\.venv`；项目实际使用的 `D:\miniconda3\envs\py312` 已安装 MCP、PyTorch、Transformers 等依赖。使用 `py312` 重跑 `eval/transport_selftest.py`，Function Calling、CLI、MCP 及 MCP → BERT 抽取四项均通过（抽取调用约 2.1 秒）。MCP 服务由客户端以独立 stdio 子进程自动启动，无需手动常驻。12 题真实模型实验仍未在本次重构后重跑。
