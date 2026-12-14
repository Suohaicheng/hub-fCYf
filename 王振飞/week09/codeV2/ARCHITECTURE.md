# codeV2 结构与调用流程

本项目按「业务工具 → 接入方式 → Agent 循环 → 使用入口」分层。三种接入方式只负责把同一组工具交给模型并执行调用，不能各自实现一套决策循环。

```text
main.py / web/app.py / eval/run_eval.py
                  │
                  ▼
         agent_app.modes.run_mode
                  │  选择 Function Calling / CLI / MCP
                  ▼
         agent_app.harness.run_agent
                  │  模型决策、工具往返、步数上限、统一轨迹
                  ▼
    agent_app.modes.{function_call,cli,mcp}
                  │  进程内函数 / 子进程命令 / stdio MCP
                  ▼
         agent_app.tools.registry
                  │  schema + dispatch
                  ▼
     agent_app.tools.{event,retrieval}
```

## 文件职责

| 位置 | 职责 |
|---|---|
| `agent_app/llm.py` | 读取模型配置，发送聊天请求 |
| `agent_app/harness.py` | 唯一的模型与工具循环，生成统一轨迹及流式事件 |
| `agent_app/modes/` | 三种工具接入实现；`run_mode` 是选择入口 |
| `agent_app/tools/event.py` | 复用第 7 周 BERT 权重和事件 schema |
| `agent_app/tools/retrieval.py` | 本地公告的字符 BM25 检索和词面比较 |
| `agent_app/tools/registry.py` | 工具清单、参数 schema、调用分发和错误归类 |
| `agent_app/tool_result.py` | 成功与失败结果的统一格式 |
| `agent_app/toolcli.py`、`mcp_server.py` | CLI 与 MCP 进程入口；不重复业务逻辑 |
| `eval/` | 传输自检、循环边界自检、真实模型测评 |

`agent_app/providers.py` 只保留旧导入路径兼容；新增代码从 `agent_app.modes` 导入。`toolcli.py` 和 `mcp_server.py` 作为独立进程入口留在原位置，避免影响现有启动命令。

## 一次调用的顺序

1. 入口调用 `run_mode`，选择 Provider；MCP 在此时连接服务并发现工具。
2. Harness 把系统提示、用户问题和工具描述发给模型。
3. 模型返回零个或多个 `tool_calls`。零个表示直接回答；有调用时，Harness 先保存整条 assistant 消息。
4. Harness 逐条解析参数，经 Provider 执行工具，回填每条对应的 tool 消息，并记录 `step`。
5. 达到步数上限时，超额调用不执行，但会回填限额消息；再给模型一次不带工具的收尾机会。
6. 命令行、网页和测评共用相同的轨迹字段：`model_calls`、`steps`、`final_answer`、`total_tokens`。每个 `model_calls` 条目包含该轮 `request`（模型参数、消息、工具定义）、`response`（公开内容和工具调用）、`usage` 和 `latency_ms`。`model_turns` 为旧读取脚本保留。

## 验证

在 `codeV2` 目录执行：

```powershell
python eval/harness_selftest.py
python eval/transport_selftest.py
python eval/cli_encoding_selftest.py
python eval/run_eval.py
```

第一项不需要 API Key；传输自检需要 MCP 和第 7 周 BERT 环境。真实模型测评需要模型密钥，具体指标见 `EVAL_REPORT.md`。
