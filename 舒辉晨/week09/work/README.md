# work · 能调用工具的助手

> 一句话：**模型负责想，循环负责做，工具负责查。** 这个项目把「大模型完成工具调用」这件事做成了一条能跑、能测、能换接法的完整链路。

参考同目录的 `code/`（第 9 周 harness 项目）的架构，但换了一套**日常实用工具**，并做了三处改造：工具不需要任何 API Key、项目不依赖 `openai` SDK、无 Key 也能验证整条链路。

---

## 1. 一分钟跑起来

```bash
cd work

# 1) 不需要 Key：先看工具清单 + 跑离线演示（模型用脚本替身，工具是真的）
D:/sdk/miniconda3/envs/py312/python.exe main.py --list-tools
D:/sdk/miniconda3/envs/py312/python.exe demo_offline.py

# 2) 不需要 Key：49 个单元测试（工具 / 循环 / 两种跨边界接法）
D:/sdk/miniconda3/envs/py312/python.exe -m unittest discover -s tests -v

# 3) 真接模型：任意 OpenAI 兼容服务
export LLM_API_KEY=sk-xxxx          # Windows PowerShell: $env:LLM_API_KEY = "sk-xxxx"
D:/sdk/miniconda3/envs/py312/python.exe main.py "杭州现在天气怎么样？"
D:/sdk/miniconda3/envs/py312/python.exe main.py "1000 人民币换成美元是多少？" --mode cli
D:/sdk/miniconda3/envs/py312/python.exe main.py "帮我加一条待办：明天买牛奶，然后列出未完成" --mode mcp
```

可选环境变量：`LLM_BASE_URL`（默认 `https://api.deepseek.com`）、`LLM_MODEL`（默认 `deepseek-chat`）、`LLM_EXTRA_HEADERS`（JSON，给需要额外鉴权头的网关）。模型请求走裸 HTTP `/chat/completions`，**不装 `openai` SDK 也能跑**，全项目只依赖 `requests`。

---

## 2. 六个工具

| 工具 | 做什么 | 数据来源 | 需要联网 | 这一层的考点 |
|---|---|---|---|---|
| `get_current_time` | 当前时间、指定时区、N 天后 | 本机时钟 + `zoneinfo` | 否 | 相对时间必须先落成具体日期；固定偏移要说清夏令时 |
| `calculate` | 数学表达式求值 | 本地 AST 白名单 | 否 | 不能用 `eval`；指数/溢出要有上限 |
| `convert_unit` | 长度/质量/数据量/时间/速度/面积/温度 | 本地换算表 | 否 | 温度是仿射变换，不能混进乘法表；中文单位名归一 |
| `get_weather` | 城市当前天气 + 1-7 天预报 | Open-Meteo（地理编码 + 预报） | 是 | 城市搜不到要 `empty`，网络挂了要 `exec_error` |
| `convert_currency` | 最新或指定日期的汇率换算 | Frankfurter（欧洲央行参考汇率） | 是 | 不支持的币种是 `empty`，不是故障 |
| `manage_todos` | 待办 增/查/完成/删/清空 | 本地 JSON（`.data/todos.json`） | 否 | 有副作用的工具：失败不能靠重试乱补，后一步参数来自前一步返回 |

六个工具覆盖了三类边界，这是刻意选的，不是凑数：

- **纯计算**（时间、算数、换算）：确定答案，模型自己算容易错，最适合交给工具；
- **联网取数**（天气、汇率）：会超时、会限频、会查不到，失败三态天然存在；
- **有状态**（待办）：会改数据，`add` 之后 `done` 需要上一轮返回的编号，多步编排才真正成立。

---

## 3. 架构

```
                 ┌──────────────────────────────┐
  用户问题 ─────▶│  harness/react.py  run_agent  │  ← 唯一的循环实现
                 └───────┬──────────────┬───────┘
                         │①要工具清单    │③执行一次调用
                         ▼              ▼
                 ┌──────────────┐  ┌──────────────────────────┐
                 │ ToolProvider │◀─│ FunctionCall / Cli / Mcp │  三种接法，各自 30~120 行
                 └──────────────┘  └────────────┬─────────────┘
                                                ▼
                                  ┌──────────────────────────────┐
                                  │ tools/registry.py dispatch() │ 6 工具 + 参数兜底
                                  └──────────────┬───────────────┘
                                                 ▼
                                  ┌──────────────────────────────┐
                                  │ tools/envelope + messages.py │ 四类消息构造
                                  └──────────────────────────────┘

  ②模型返回 tool_calls ─▶ 整条回填 assistant + 逐条追加 tool 结果 ─▶ 再问
  ④没有 tool_calls ────▶ 收尾；步数用尽 ────▶ 再给一次「只说话」的收尾调用
```

循环只认 `ToolProvider` 的两个方法（`openai_tools()` / `call()`），所以**换接入方式不需要动循环**。轨迹统一成 `common/trajectory.py` 的 `Step/Trajectory`，命令行、演示脚本、测试读的是同一份结构。

四个必须处理对的细节，代码里都写了注释：

1. 一条 assistant 消息可能带**多个** `tool_calls`：整条先回填一次，再逐条追加 `tool` 结果，顺序错了下一次请求直接 400；
2. 参数可能不是合法 JSON：当失败处理，把原因喂回去，不让进程崩；
3. 步数用尽要给一次「不带工具、只准总结」的收尾机会，否则这题作废；
4. 步数在**批内**也可能用完：剩余调用不执行，但每个 `tool_call_id` 仍要回一条「未执行」的消息。

---

## 4. 三种接法

| 方式 | 模型看到什么 | 执行路径 | 代码量 | 代价 |
|---|---|---|---|---|
| `function_call` | 六个工具的结构化 schema | 进程内直调 | 31 行 | 工具清单每次请求都要进 prompt |
| `cli` | 只有一个工具 `run_cli(command)` | 子进程 + 子命令白名单 + 60s 超时 | 170 行 | 没有 schema 兜底，参数靠模型自己写对 |
| `mcp` | 连上服务端后 `tools/list` 自动发现 | stdio JSON-RPC 2.0 | 217 行（另加 121 行服务端） | 多一层进程与序列化 |

命令行接法的安全边界是显式划的：**子命令白名单 + 不走 shell + 拦截 `| > < ; && $()`**。被拒绝时会明确告诉模型「本接法不支持管道，多步请分次调用」，而不是丢一句 argparse 用法报错——后者模型根本不知道为什么错。

MCP 那一侧是**为讲清原理写的最小实现**（覆盖 `initialize` / `tools/list` / `tools/call`），不是完整 spec。要接真实 MCP 生态，把服务端换成官方 SDK 即可，客户端 Provider 不用改。

---

## 5. 工具返回内容 = 提示词

`tools/messages.py` 是这套代码里最该先读的文件。工具的返回值不是日志，它会被原样拼进上下文，直接决定模型下一步做什么。

四条硬规则，全部由四个构造器统一产出：

| 构造器 | 用途 | 硬规则 |
|---|---|---|
| `ok_block` | 成功 | 必带**单位 / 时间 / 来源**；长列表截断并交代总数 |
| `empty_block` | 接口正常但没这个数据 | 说清「这不是故障」，给换参数/换实体的下一步，显式写「不要编造」 |
| `fail_block` | 接口坏了 | 与 `empty` 严格分开：重试或换工具 |
| `param_block` | 参数不合法 | 必须给「期望格式 + 正确示例」，否则模型只会原样重发 |

两个反直觉的细节：价格类数字**不加千分位逗号**（模型抄 `1,455.00` 容易漏位，抄错就会被判成编造）；错误消息一律带「下一步」，只写「失败」等于让模型猜。

措辞档位可用环境变量切换，用于做对照实验：

```bash
MESSAGE_STYLE=terse   # terse | plain | full（默认）
```

---

## 6. 怎么验证（都不需要 Key）

| 手段 | 验证什么 | 命令 |
|---|---|---|
| `main.py --list-tools` | 六个工具的 schema 与描述是否完整 | 见上 |
| `demo_offline.py` | 循环的四种行为：单调用 / 多调用 / 失败恢复 / 步数用尽 | 见上 |
| `tests/test_tools.py` | 每个工具的正常路径与边界（含 `eval` 注入、除零、单位不匹配、待办编号不存在） | `-m unittest tests.test_tools -v` |
| `tests/test_loop.py` | 用脚本化模型驱动真实循环：多调用回填、非法 JSON、预算跳过、token 统计 | `-m unittest tests.test_loop -v` |
| `tests/test_modes.py` | 真起子进程 / 真走 stdio：命令行白名单、命令注入拦截、MCP 发现与调用 | `-m unittest tests.test_modes -v` |

`demo_offline.py` 里的模型是**脚本替身**，输出会明确标注「脚本替身（非真实模型）」，token 记为 0。它验证的是链路，不是模型能力。

单独敲工具（脱离 Agent，确认数据源真的可用）：

```bash
D:/sdk/miniconda3/envs/py312/python.exe modes/cli/toolcli.py weather --city 杭州 --days 3
D:/sdk/miniconda3/envs/py312/python.exe modes/cli/toolcli.py fx --amount 1000 --from CNY --to USD
D:/sdk/miniconda3/envs/py312/python.exe modes/cli/toolcli.py unit --value 5 --from-unit km --to-unit mi
```

---

## 7. 加一个工具要改哪里

1. 在 `tools/` 下写实现，返回 `envelope.ok / empty / fail / param` 之一（**不要抛异常**）；
2. 在 `tools/registry.py` 的 `TOOL_IMPLS` 与 `TOOL_SPECS` 各加一条，描述里写清「什么时候不该用它」；
3. 命令行走法的 `toolcli.py` 加一个子命令并加进白名单；MCP 与函数调用**不用改**（自动发现）。

两个方法就能接一个新的执行方式：

```python
class MyProvider:
    name = "my_mode"

    def openai_tools(self) -> list[dict]:
        return registry.get_specs()

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)
```

---

## 8. 目录

```
work/
├── main.py                  # 命令行入口（三种接法 + --list-tools + --json）
├── demo_offline.py          # 脚本替身驱动的离线演示（无 Key 验证链路）
├── common/
│   ├── llm_client.py        # OpenAI 兼容 /chat/completions，裸 HTTP
│   └── trajectory.py        # 统一 Step / Trajectory
├── harness/react.py         # ReAct 主循环（三种接法唯一实现）
├── tools/
│   ├── registry.py          # schema 一处定义，三种接法共用
│   ├── envelope.py          # 六个工具返回同一信封
│   ├── messages.py          # 四类消息构造器（可切三档措辞）
│   ├── http.py              # 超时 / 重试 / 连接池重建 / 失败归一
│   ├── clock.py  calc.py  units.py  weather.py  currency.py  todo.py
├── modes/
│   ├── function_call/runner.py
│   ├── cli/{runner.py, toolcli.py}
│   └── mcp/{server.py, runner.py}
├── tests/                   # 49 个用例，零外部依赖
└── .data/todos.json         # 待办数据（运行时生成，已在 .gitignore）
```

---

## 9. 已知限制

- 天气与汇率是**免费公开接口**，会限频、会改字段；两者都做了超时与重试，但没法保证永远可用。断网时这两个工具会返回 `exec_error`，这正是设计里的失败态。
- 天气是**预报模型**，不是实况观测站；汇率是**欧洲央行参考价**，不含手续费。两处都在返回里写明了，回答时模型应复述。
- `manage_todos` 是单文件存储，没有并发控制。多人同时写会互相覆盖；要并发就换成 SQLite 或加文件锁。
- MCP 侧是最小实现，未覆盖资源、采样、提示词模板；`protocolVersion` 固定为 `2024-11-05`。
- 步数上限、温度等参数目前走命令行/环境变量，没有按请求传参——单人使用没问题，做多用户服务时要改。
- 没有做评测集。`tests/` 验证的是「链路正确」，不是「模型表现」；要量 Agent 行为（工具选择率、溯源率、失败恢复率），得另建题集 + 规则判分器，参考 `../code/agent_eval/`。
