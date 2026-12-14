# modes/mcp —— 跨进程协议（stdio JSON-RPC + 自动发现）

**一句话定位**：把同一套工具包成一个 MCP server 声明出去，客户端连上后 `list_tools` **自动发现**能力 —— 工具不再写进 prompt。

**怎么跑**

```powershell
python main.py "5+3 等于几" --mode mcp
python main.py "帮我判断这两句话是不是一个意思：'贵州茅台发布年报' 和 '茅台公布年度报告'" --mode mcp

# 单独起 server（由客户端拉起进程是更常见的用法，这里只用于排查）
python modes/mcp/server.py
```

**两个文件的分工**

- `server.py`：用 `FastMCP` 把两个工具声明成 `@mcp.tool()`；返回值统一由 `_wrap()` 序列化成
  `{"ok", "error_type", "content"}` —— **MCP 通道默认只传文本**，不这样包装，失败态就丢了。
- `runner.py`：`stdio_client` 拉起 server → `initialize()` → `list_tools()` → 把 MCP 的 `inputSchema`
  转成 OpenAI 的 `tools` 格式（两边本来就是同一套 JSON Schema），然后交给同一个 `run_agent`。

**必须显式传 `env=dict(os.environ)`**：`stdio_client` 默认只给子进程一个过滤后的安全子集，
PATH 等变量可能缺失，导致子进程里调用 PowerShell 等系统命令失败。

**代价**：多一层进程/协议与序列化；协议与 SDK 版本差异要盯着。

**产物**：终端轨迹。
