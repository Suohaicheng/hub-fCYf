"""
统一入口：一条命令切换四种运行方式（function_call / cli / mcp / no_tools）。

三种接入方式各有自己的 runner，但对外都是同一个签名：
  run(question, emit=..., max_steps=...) -> Trajectory
所以差异只收敛在入口这一个分支里，和 service/app.py 的分派逻辑同源。

用法：
  python main.py "5+3 等于几" --mode function_call
  python main.py "帮我判断这两句话是不是一个意思：'贵州茅台发布年报' 和 '茅台公布年度报告'" --mode cli
  python main.py "5+3 等于几" --mode mcp
  python main.py "5+3 等于几" --mode no_tools --json
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

MODES = ("function_call", "cli", "mcp", "no_tools")


def _preview(text: str, limit: int = 180) -> str:
    """终端里一行放不下完整观察，截断并保留换行感。"""
    text = (text or "").replace("\n", " ⏎ ")
    return text if len(text) <= limit else text[:limit] + "…"


def _console_emit(event: dict) -> None:
    """把 runner 推过来的事件实时打到终端，现场演示能看到「一步步想」。"""
    kind = event.get("type")
    if kind == "start":
        tools = ", ".join(event.get("tools") or []) or "（无）"
        print(f"[开始] 模式={event.get('mode')} 工具={tools}")
    elif kind == "tool_start":
        args = json.dumps(event.get("args"), ensure_ascii=False)
        print(f"[步骤 {event.get('step')}] 调用 {event.get('tool')} 参数={args}")
    elif kind == "step":
        step = event.get("step") or {}
        status = "ok" if step.get("ok") else f"失败({step.get('error_type')})"
        print(f"           └ {status} {step.get('latency_ms', 0)}ms："
              f"{_preview(step.get('observation', ''))}")
    elif kind == "error":
        print(f"[错误] {event.get('message')}", file=sys.stderr)


def _run(mode: str, question: str, emit, max_steps: int):
    """按模式分派。MCP 的 runner 自己管事件循环，所以只有它走同步入口。"""
    if mode == "mcp":
        from modes.mcp.runner import run
        return run(question, emit=emit, max_steps=max_steps)

    if mode == "no_tools":
        from harness.react import NoToolProvider, run_agent
        return asyncio.run(run_agent(question, NoToolProvider(),
                                     max_steps=max_steps, emit=emit))

    from modes.cli.runner import run as run_cli
    from modes.function_call.runner import run as run_fc
    target = run_cli if mode == "cli" else run_fc
    return asyncio.run(target(question, emit=emit, max_steps=max_steps))


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Agent 统一入口：Function Call / CLI / MCP / 无工具对照。",
    )
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--mode", choices=MODES, default="function_call",
                        help="工具接入方式（默认 function_call）")
    parser.add_argument("--max-steps", type=int, default=8,
                        help="最多工具调用步数（默认 8）")
    parser.add_argument("--json", action="store_true",
                        help="只输出完整轨迹 JSON（不打印过程）")
    args = parser.parse_args()

    emit = None if args.json else _console_emit
    try:
        traj = _run(args.mode, args.question, emit, args.max_steps)
    except Exception as e:  # 未配置 Key、依赖缺失等都在这里给出一行可读错误
        print(f"[错误] {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"\n[回答] {traj.final_answer or '（无）'}")
        print(f"[统计] 步数={traj.step_count} 失败={traj.error_count} "
              f"耗时={traj.total_ms}ms tokens={traj.total_tokens}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
