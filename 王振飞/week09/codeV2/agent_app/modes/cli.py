"""白名单 CLI 子进程接入。"""

import asyncio
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CLI_SPEC = {"type": "function", "function": {
    "name": "run_cli", "description": "调用金融公告命令行工具。子命令："
    "extract --text <公告原文> [--decoder linear|crf]；"
    "schema [--event-type <类型>]；"
    "search --query <公告原文> [--k 3]；"
    "compare --a <文本1> --b <文本2>。含空格的值用双引号包围；只支持这些子命令。",
    "parameters": {"type": "object", "properties": {"command": {"type": "string",
        "description": "不含可执行文件名的命令，例如 extract --text \"甲公司拟回购股份。\""}},
                   "required": ["command"], "additionalProperties": False}}}


class CliProvider:
    name = "cli"

    def openai_tools(self):
        return [CLI_SPEC]

    async def call(self, name, args):
        if name != "run_cli":
            return {"ok": False, "error_type": "unknown_tool", "content": f"CLI 模式没有 {name}"}
        raw = args.get("command", "")
        if not isinstance(raw, str) or len(raw) > 5000:
            return {"ok": False, "error_type": "invalid_args", "content": "command 必须为字符串，最多 5000 字"}
        try:
            argv = shlex.split(raw)
        except ValueError as exc:
            return {"ok": False, "error_type": "invalid_args", "content": str(exc)}
        if not argv or argv[0] not in {"extract", "schema", "search", "compare"}:
            return {"ok": False, "error_type": "unknown_tool", "content": "仅允许 extract、schema、search、compare"}
        started = time.perf_counter()
        try:
            child_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
            proc = await asyncio.to_thread(subprocess.run,
                [sys.executable, "-X", "utf8", str(ROOT / "agent_app" / "toolcli.py"), *argv],
                capture_output=True, text=True, encoding="utf-8", timeout=90, env=child_env)
            result = json.loads(proc.stdout)
            if not isinstance(result, dict):
                raise ValueError("CLI 未返回 JSON 对象")
            result["latency_ms"] = round((time.perf_counter() - started) * 1000)
            return result
        except subprocess.TimeoutExpired:
            return {"ok": False, "error_type": "timeout", "content": "CLI 工具执行超过 90 秒"}
        except (ValueError, json.JSONDecodeError) as exc:
            return {"ok": False, "error_type": "exec_error", "content": f"CLI 响应无效：{exc}"}


