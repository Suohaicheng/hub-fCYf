"""
统一入口：在终端里跑一次 Agent 问答，并把轨迹逐步打出来。

用法：
  python main.py "杭州现在天气怎么样？"
  python main.py "5 公里等于多少英里" --mode cli
  python main.py "帮我加一条待办：明天买牛奶" --mode mcp
  python main.py --list-tools                 # 只打印工具清单

三种模式共用同一套工具、同一个循环、同一份轨迹，只是接入方式不同。
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

MODES = ("function_call", "cli", "mcp")


def make_printer():
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            tools = ", ".join(event.get("tools") or []) or "（无）"
            print(f"\n[模式] {event['mode']}    [模型] {event.get('model') or '-'}")
            print(f"[工具] {tools}\n")
        elif etype == "tool_start":
            print(f"  -> 第 {event['step']} 步  {event['tool']}  {event.get('args') or {}}")
        elif etype == "step":
            s = event["step"]
            flag = "OK  " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:200]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            tokens = t.get("total_tokens") or {}
            skipped = f" / 跳过 {t['skipped_calls']} 次" if t.get("skipped_calls") else ""
            print(
                f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次{skipped} / "
                f"{t['total_ms']}ms / token {tokens}"
            )
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def print_tool_catalog() -> None:
    from tools import registry

    print(f"\n共 {len(registry.TOOL_SPECS)} 个工具（全部无需额外 API Key）：\n")
    for spec in registry.TOOL_SPECS:
        fn = spec["function"]
        params = fn["parameters"]
        required = set(params.get("required") or [])
        print(f"  {fn['name']}")
        print(f"    {fn['description']}")
        for pname, pinfo in params.get("properties", {}).items():
            mark = "*" if pname in required else " "
            print(f"    {mark}{pname}: {pinfo.get('description', '')}")
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description="能调用工具的助手")
    parser.add_argument("question", nargs="?", help="要问的问题")
    parser.add_argument("--mode", choices=MODES, default="function_call")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    parser.add_argument("--list-tools", action="store_true", help="打印工具清单后退出")
    args = parser.parse_args()

    if args.list_tools:
        print_tool_catalog()
        return 0

    if not args.question:
        parser.error("需要一个问题，或用 --list-tools 查看工具清单")

    # 先确认模型配置。不预检的话，「没配 Key」会在十几层调用栈之后才炸，
    # 用户看到的是 traceback，其实只需要一句「去设环境变量」。
    from common import llm_client

    if not llm_client.is_configured():
        print("[配置错误] 未配置模型 API Key。")
        print('  PowerShell:  $env:LLM_API_KEY = "sk-xxxx"')
        print("  bash:        export LLM_API_KEY=sk-xxxx")
        print("  可选：LLM_BASE_URL（默认 https://api.deepseek.com）、LLM_MODEL（默认 deepseek-chat）")
        return 2

    emit = (lambda _e: None) if args.json else make_printer()

    try:
        if args.mode == "function_call":
            from modes.function_call.runner import run as run_fc

            traj = asyncio.run(run_fc(args.question, emit=emit, max_steps=args.max_steps))
        elif args.mode == "cli":
            from modes.cli.runner import run as run_cli

            traj = asyncio.run(run_cli(args.question, emit=emit, max_steps=args.max_steps))
        else:
            from modes.mcp.runner import run as run_mcp

            traj = run_mcp(args.question, emit=emit, max_steps=args.max_steps)
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        return 2
    except llm_client.LLMRequestError as e:
        print(f"\n[模型服务错误] {e}")
        print("  检查：1) LLM_BASE_URL 是否可访问；2) Key 是否有效、余额是否充足；")
        print("        3) 需要额外鉴权头的网关，用 LLM_EXTRA_HEADERS 传 JSON。")
        return 3

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
