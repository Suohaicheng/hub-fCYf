# Week 09 作业：工具驱动的智能计算器

本目录是独立项目。React 构建网页版计算器；Python 实现 ReAct（模型决策 → 工具调用 → 结果观察）循环。支持 Function Calling、MCP、CLI 三种真实工具执行方式，共用 15 个运算函数和同一套轨迹格式。所有计算按钮和自然语言输入都走模型入口，前端不计算答案。

## 启动

需要 Python 3.10+、Node.js 20.19+（推荐 22）及 npm 或 pnpm。

在本目录执行：

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# 编辑 .env，填写自己的 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
cd frontend
npm install
npm run build
cd ..
python main.py
```

浏览器打开 **http://127.0.0.1:8023**。如果使用 pnpm，把上面的 npm 换成 pnpm 即可。
已有 `.env` 时不要覆盖它；修改配置后需要重启后端。API Key 只在 Python 后端读取，不发送到浏览器，也不写入轨迹。

开发时，先在本目录执行 `python main.py`，再在第二个终端进入 `frontend` 执行 `npm run dev`；打开前端终端显示的地址（通常为 http://127.0.0.1:5173）。Vite 将 `/api` 请求转发到 8023。

## 三种调用方式

网页计算器上方可以切换 **Function Calling / MCP / CLI**。每次计算、历史记录和导出的轨迹都带有 `mode`；执行中不可切换，读取旧记录时会恢复原模式。

| 方式 | 模型看到的工具 | 实际执行路径 |
| --- | --- | --- |
| Function Calling | 15 个运算函数的 JSON Schema | 模型选择函数 → 当前进程 dispatch → 运算函数 |
| MCP | 从独立 MCP 服务的 `tools/list` 动态发现的 15 个工具 | 模型选择工具 → MCP `tools/call` → stdio 独立服务 → 运算函数 |
| CLI | 一个 `run_cli(command)` 工具，包含 15 个计算子命令的用法 | 模型生成如 `add --a 3 --b 5` → Python 子进程解析命令 → 运算函数 |

MCP 和 CLI 的模型决策仍使用兼容的 `tool_calls` 协议；这里的区别是模型如何看到工具、工具如何执行。MCP 经过真实初始化、发现、调用和关闭流程，CLI 真实启动子进程，不是在原进程中改个模式名称。CLI 使用白名单、参数数组和 `shell=False`，只能调用计算器子命令。子进程不需要模型密钥，启动时会剔除 LLM/DeepSeek/OpenAI 相关环境变量。

MCP 服务会随每次计算自动启动并在结束时关闭，无需手动启动。MCP 初始化、发现和调用超时为 15 秒，CLI 单次子进程超时为 15 秒。两者在逐步日志中记录传输方式；MCP 记录协议方法、服务名称及错误标记，CLI 记录原命令、解析后的参数列表和进程退出码。`latency_ms` 包含传输开销。

也可以在本目录直接运行模型计算：

```powershell
python main.py --question "(3+5)的平方再除以4" --mode function_call
python main.py --question "(3+5)的平方再除以4" --mode mcp
python main.py --question "(3+5)的平方再除以4" --mode cli
```

下面的命令用于单独检查工具，不调用模型：

```powershell
python calculator/toolcli.py add --a 3 --b 5
python calculator/toolcli.py square_root --x 144
python calculator/toolcli.py multiply --a=-3 --b=5
```

CLI stdout 始终输出单个 JSON 对象；成功退出码为 0，参数或运算错误为 1。负数尤其是负的科学计数法建议使用 `--a=-1e-8` 的等号形式。

若要将工具服务接入外部 MCP 客户端，服务启动参数是自己的 Python 绝对路径，加上 `-X utf8 <codeV1绝对路径>/calculator/mcp_server.py`；传输方式为 stdio，不需要给该工具服务配置模型密钥。

## 运算与示例

支持加、减、乘、除、平方、平方根、幂、百分数转换、倒数、变号、取余、阶乘、对数、正弦、余弦，共 15 个独立工具。工具均有 JSON Schema，由模型选择名称与参数，Python 白名单分派，不使用 `eval`。

- `(3 + 5) 的平方，再除以 4`：add(3,5) → 8 → square(8) → 64 → divide(64,4) → 16。
- `144 的平方根加上 7 × 8`：square_root(144)、multiply(7,8) → add(12,56) → 68。
- `200 的 15% 是多少？`：percentage(15) → 0.15 → multiply(200,0.15) → 30。
- `1 除以 0`、`负数 -9 的平方根`：工具返回明确的数学错误，模型解释错误。

百分数按钮 `%` 表示除以 100；取余请明确输入“取余”。三角函数使用弧度。实数计算使用 Python 数值，浮点数存在精度限制，不适合需要十进制精确记账的用途。单个输入参数绝对值上限为 1e100，阶乘支持 0~170 的整数。默认最多执行 16 次工具调用，API 可调整到 1~32 次；达到上限会保存已执行步骤并明确报错。

## 每条轨迹都会保存

每次请求都有唯一 ID，保存到 `outputs/trajectories/<id>.json`。前端实时显示“模型选择工具 / 执行工具 / 观察结果”，支持历史回放和下载 JSON。

保存字段包括：用户问题、模型名、调用方式、完整公开消息序列（system/user/assistant/tool）、工具调用 ID、原始参数与解析参数、函数返回值或错误、传输详情、工具耗时、每轮 token 用量和累计 token、事件时间戳、运行状态与总耗时。事件还包括传输启动、工具发现和正常关闭。时间戳以 UTC 保存，网页历史时间按浏览器本地时区显示。

每个事件先写盘再推给网页，采用临时文件替换方式，避免读取到半份 JSON。即使模型请求失败、工具参数错误或网页断开，已完成的轨迹仍保存；服务进程被强行终止时，记录可能保留为 `running`。轨迹记录可观察的调用过程，不记录模型隐藏思维链。

## 目录与调用链

```text
codeV1/
  main.py                     # 启动入口
  calculator/
    server.py                 # FastAPI、SSE 推送、历史查询与下载
    agent.py                  # ReAct 循环和逐事件轨迹持久化
    providers.py              # Function Calling / MCP / CLI 适配
    mcp_server.py             # 独立的 MCP stdio 工具服务
    toolcli.py                # 独立的白名单计算命令行
    llm.py                    # OpenAI 兼容 Chat Completions 客户端
    tools.py                  # 15 个运算函数、schema、参数校验与分派
  frontend/
    src/main.jsx              # React 计算器、轨迹面板与历史记录
    src/style.css             # 响应式页面
  tests/test_calculator.py    # 运算边界、模型协议与 HTTP 集成测试
  tests/test_transports.py    # 真实 CLI/MCP 进程与三模式集成测试
  eval_modes.py               # 真实模型三模式对比检查
  outputs/trajectories/       # 运行时生成，不提交 Git
```

`React → POST /api/calculate → 模型返回 tool_calls → dispatch → tool 消息回填 → 再次调用模型 → 最终回答`。
同轮多个工具调用各自回填对应 `tool_call_id`；有前后依赖的运算通过多轮调用完成。API Key 未配置时页面显示配置提示，不伪造模型调用或计算结果。

## 检查

```powershell
python -m unittest discover -s tests -v
cd frontend
npm run build
```

自动测试使用脚本化模型响应，覆盖 15 种函数、非法输入、多轮依赖、同轮多工具、非法 JSON、未知工具、除零与失败保存、步数限制、累计 token、SSE、历史与 JSON 下载。CLI 和 MCP 使用真实子进程，验证三种执行方式的运算结果一致、MCP 工具发现、错误响应，以及 CLI 不接受任意 shell 命令。

配置有效密钥后，运行 `python eval_modes.py`，使用真实模型分别完成同一个复合计算；每条轨迹照常保存，摘要写入 `outputs/mode_comparison.json`。此命令产生真实模型请求。自动测试中的模型替身不代表真实模型理解能力。
