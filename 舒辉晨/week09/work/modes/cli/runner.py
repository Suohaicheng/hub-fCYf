"""
命令行接法：只给模型一个工具 run_cli(command)，让它自己拼命令行。

这一层的教学价值不是「多一种接法」，而是暴露两件事：

1. schema 帮不上忙了。函数调用模式下参数结构由 schema 约束；
   这里模型输出的是一整条命令字符串，参数名拼错、顺序错全靠它自己。
   失败形态也从「参数类型不对」变成「命令不存在 / 参数不认识」。

2. 安全边界必须自己划。命令字符串一旦进 shell 就是任意代码执行，
   所以这里做两道限制：子命令白名单 + 不走 shell（避开管道和重定向）。
   演示时可以让模型去执行 rm -rf，看白名单怎么把它挡住。

执行方式用子进程而不是直接调函数，是为了真实——真实项目里工具
往往是独立的可执行程序。
"""

import shlex
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLCLI = PROJECT_ROOT / "modes" / "cli" / "toolcli.py"

sys.path.insert(0, str(PROJECT_ROOT))

from harness.react import Emit, run_agent  # noqa: E402

# 白名单：不在表里的子命令一律拒绝，不进入子进程。
ALLOWED_SUBCOMMANDS = {"time", "calc", "unit", "weather", "fx", "todo"}

CLI_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "run_cli",
        "description": (
            "执行一条工具命令并返回输出。可用子命令：\n"
            "  time --timezone Asia/Shanghai --offset-days 1          当前时间/相对日期\n"
            "  calc --expression \"(128*3-24)/4\"                        数学计算\n"
            "  unit --value 5 --from-unit km --to-unit mi              单位换算\n"
            "  weather --city 杭州 --days 3                            天气\n"
            "  fx --amount 100 --from CNY --to USD --date 2026-12-01   汇率\n"
            "  todo --action list --status open                        待办清单\n"
            "  todo --action add --text \"买牛奶\" --due 2026-12-12\n"
            "  todo --action done --todo-id 3\n"
            "只支持以上子命令，不支持管道、重定向、&& 与其他 shell 语法。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "完整命令（不含可执行文件名），如 unit --value 5 --from-unit km --to-unit mi",
                }
            },
            "required": ["command"],
        },
    },
}


class CliProvider:
    name = "cli"

    def openai_tools(self) -> list[dict]:
        return [CLI_TOOL_SPEC]

    async def call(self, tool_name: str, args: dict) -> dict:
        started = time.perf_counter()

        def elapsed() -> int:
            return int((time.perf_counter() - started) * 1000)

        if tool_name != "run_cli":
            return {
                "ok": False,
                "content": f"【参数错误】命令行接法只提供 run_cli，收到 {tool_name}。",
                "error_type": "exec_error",
                "latency_ms": 0,
            }

        raw = (args.get("command") or "").strip()
        if not raw:
            return {
                "ok": False,
                "content": "【参数错误】command 不能为空。正确写法示例：calc --expression \"1+2\"",
                "error_type": "exec_error",
                "latency_ms": 0,
            }

        # 管道、重定向、命令串联、命令替换：一律拒绝，并且要说清楚为什么。
        # 这些符号本身在 shell=False 下是惰性的（不会被执行），但如果放过去，
        # 模型收到的会是一句 argparse 的用法报错，它根本不知道为什么错。
        blocked = [ch for ch in ("|", ">", "<", ";", "&&", "`", "$(") if ch in raw]
        if blocked:
            return {
                "ok": False,
                "content": (
                    f"【命令被拒绝】命令里含有 {'、'.join(blocked)}。"
                    "本接法不支持管道、重定向、命令串联或命令替换；"
                    "一次只能执行一条子命令。需要多步请分开调用多次。"
                ),
                "error_type": "exec_error",
                "latency_ms": elapsed(),
            }

        try:
            argv = shlex.split(raw)
        except ValueError as e:
            return {
                "ok": False,
                "content": f"【参数错误】命令无法解析（{e}），引号可能没配对。请重新写一条命令。",
                "error_type": "exec_error",
                "latency_ms": 0,
            }

        sub = argv[0] if argv else ""
        if sub not in ALLOWED_SUBCOMMANDS:
            return {
                "ok": False,
                "content": (
                    f"【命令被拒绝】`{sub}` 不在白名单内，没有执行。"
                    f"可用子命令：{', '.join(sorted(ALLOWED_SUBCOMMANDS))}。"
                    "请改用上面这些子命令。"
                ),
                "error_type": "exec_error",
                "latency_ms": elapsed(),
            }

        try:
            proc = subprocess.run(
                [sys.executable, str(TOOLCLI), *argv],
                capture_output=True,
                timeout=60,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(PROJECT_ROOT),
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "content": "【调用失败】命令执行超时（60 秒）。下一步：稍后重试，或换一个更轻的命令。",
                "error_type": "timeout",
                "latency_ms": elapsed(),
            }

        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()

        if proc.returncode != 0:
            etype = "exec_error"
            if "error_type=empty" in err:
                etype = "empty"
            elif "error_type=timeout" in err:
                etype = "timeout"
            return {
                "ok": False,
                "content": out or err or "命令执行失败，没有输出。",
                "error_type": etype,
                "latency_ms": elapsed(),
            }

        return {"ok": True, "content": out, "error_type": None, "latency_ms": elapsed()}


async def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    return await run_agent(question, CliProvider(), max_steps=max_steps, emit=emit)
