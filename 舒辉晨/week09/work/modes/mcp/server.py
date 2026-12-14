"""
跨进程工具服务端（MCP 风格，简化实现）。

协议：stdio 上的 JSON-RPC 2.0，一行一条消息（MCP 的 stdio 传输就是这么走的）。
覆盖三个方法 + 一个通知：
  initialize     握手，回报 protocolVersion / capabilities / serverInfo
  tools/list     把 registry 里的 schema 报出去（工具不再写进 prompt）
  tools/call     执行一次调用，结果包在 content[].text 里
  notifications/initialized  客户端发来的通知，不回复

这是为了讲清「工具可以住在另一个进程里」而写的最小实现，
未覆盖采样、资源、提示词模板等 MCP 的其余部分。要接真实 MCP 生态，
把这里换成官方 SDK 的 server 即可——客户端那一侧的 Provider 不用改。
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools import registry  # noqa: E402

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "work-tools", "version": "0.1.0"}


def _send(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _result(msg_id, result: dict) -> None:
    _send({"jsonrpc": "2.0", "id": msg_id, "result": result})


def _error(msg_id, code: int, message: str) -> None:
    _send({"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}})


def _tools_payload() -> dict:
    tools = []
    for spec in registry.TOOL_SPECS:
        fn = spec["function"]
        tools.append(
            {
                "name": fn["name"],
                "description": fn["description"],
                "inputSchema": fn["parameters"],
            }
        )
    return {"tools": tools}


def handle(msg: dict) -> None:
    method = msg.get("method")
    msg_id = msg.get("id")

    # 通知没有 id，也不需要回复
    if method and method.startswith("notifications/"):
        return

    if method == "initialize":
        _result(
            msg_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
        )
        return

    if method == "ping":
        _result(msg_id, {})
        return

    if method == "tools/list":
        _result(msg_id, _tools_payload())
        return

    if method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name") or ""
        args = params.get("arguments") or {}
        result = registry.dispatch(name, args)
        _result(
            msg_id,
            {
                "content": [
                    {"type": "text", "text": json.dumps(result, ensure_ascii=False)}
                ],
                "isError": not result.get("ok", False),
            },
        )
        return

    _error(msg_id, -32601, f"方法不存在：{method}")


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            _error(None, -32700, "收到不是合法 JSON 的消息")
            continue

        try:
            handle(msg)
        except Exception as e:  # 任何内部异常都不能让服务端进程退出
            _error(msg.get("id"), -32603, f"服务端内部错误：{type(e).__name__}: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
