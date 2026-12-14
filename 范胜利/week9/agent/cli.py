# -*- coding: utf-8 -*-
"""命令行入口：单次提问、交互模式、健康检查。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

from .factory import build_agent, health

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
CYAN, GREEN, YELLOW, RED = "\033[36m", "\033[32m", "\033[33m", "\033[31m"


def _color(text: str, code: str, enabled: bool) -> str:
    return f"{code}{text}{RESET}" if enabled else text


def _print_trace(result, color: bool) -> None:
    for step in result.steps:
        head = _color(f"[{step.index}] {step.action}", CYAN, color)
        print(f"\n{head}  {DIM}{step.thought}{RESET if color else ''}")
        args = json.dumps(step.arguments, ensure_ascii=False)
        print(f"    {DIM}参数{RESET if color else ''} {args}")
        status = _color("✓", GREEN, color) if step.ok else _color("✗", RED, color)
        observation = step.observation or step.error or ""
        observation = " ".join(observation.split())
        if len(observation) > 320:
            observation = observation[:320] + "…"
        print(f"    {status} {step.latency_ms:.1f}ms  {observation}")
        if step.error and step.ok:
            print(f"    {_color('提示', YELLOW, color)}：{step.error}")


def _banner(agent, color: bool) -> None:
    info = health(agent)
    model = info["model"]
    print(_color("week9 · 工具型 Agent", BOLD, color))
    print("把第 5 周训练好的字符级 SFT 小模型封装为 local_lm 工具，"
          "与计算器 / 文本统计 / 知识库检索协作。")
    print(f"{DIM}规划器{RESET if color else ''}: {info['planner']}    "
          f"{DIM}工具{RESET if color else ''}: {', '.join(t['name'] for t in info['tools'])}")
    state = "就绪" if model["ready"] else "降级（缺 PyTorch 或模型文件）"
    print(f"{DIM}模型{RESET if color else ''}: {model['checkpoint']} "
          f"({model['checkpoint_mb']} MB) · {state}")
    print()


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="week9 工具型 Agent：往期 SFT 小模型 + 计算器 + 知识库",
    )
    parser.add_argument("query", nargs="*", help="要问的问题；留空则进入交互模式")
    parser.add_argument("-i", "--interactive", action="store_true", help="进入交互模式")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON（含轨迹）")
    parser.add_argument("--no-trace", action="store_true", help="不打印工具轨迹")
    parser.add_argument("--planner", default="auto", choices=["auto", "rules", "remote"],
                        help="规划器；auto 在配置了 API 时优先远程")
    parser.add_argument("--model-path", default=None, help="自定义 checkpoint 路径")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--health", action="store_true", help="打印健康检查后退出")
    parser.add_argument("--list-tools", action="store_true", help="打印工具 schema 后退出")
    args = parser.parse_args(argv)

    color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    try:
        agent = build_agent(
            model_path=args.model_path, device=args.device,
            planner=args.planner, max_steps=args.max_steps,
        )
    except Exception as exc:
        print(f"初始化失败：{exc}", file=sys.stderr)
        return 2

    if args.health:
        print(json.dumps(health(agent), ensure_ascii=False, indent=2))
        return 0
    if args.list_tools:
        print(json.dumps(agent.tools.specs(), ensure_ascii=False, indent=2))
        return 0

    query = " ".join(args.query).strip()
    interactive = args.interactive or not query and sys.stdin.isatty()
    if not query and not interactive:
        parser.print_help()
        return 0

    if not args.json:
        _banner(agent, color)

    if query:
        return _run_once(agent, query, args, color)

    print("交互模式：输入问题回车；/exit 退出，/health 查看状态，/tools 查看工具。")
    while True:
        try:
            line = input(_color("你 > ", CYAN, color)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/exit", "/quit", "exit", "quit"):
            break
        if line == "/health":
            print(json.dumps(health(agent), ensure_ascii=False, indent=2))
            continue
        if line == "/tools":
            for spec in agent.tools.specs():
                print(f"- {spec['name']}: {spec['description']}")
            continue
        _run_once(agent, line, args, color)
    return 0


def _run_once(agent, query: str, args, color: bool) -> int:
    try:
        result = agent.run(query)
    except Exception as exc:
        print(f"运行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if not args.no_trace:
        _print_trace(result, color)
        print()
    print(_color("Agent > ", GREEN, color) + result.answer)
    meta = f"{result.elapsed_ms:.0f} ms · {len(result.steps)} 步 · planner={result.planner}"
    print(f"\n{DIM}{meta}{RESET if color else ''}")
    for warning in result.warnings:
        print(_color(f"! {warning}", YELLOW, color))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
