"""统一命令行入口。

    python cli.py tools                               # 看六个工具的 schema
    python cli.py ask "我最近一个月体重变化多少" --mode function_call
    python cli.py ask "..." --mode cli|mcp|no_tools   # 同一问题的三种接法
    python cli.py eval --modes function_call,no_tools # 跑评测集，出双轨分数
    python cli.py selftest                            # 判分器自检（10 条坏轨迹）
    python cli.py exp all|e1|e2|e3|e4|e5              # 五个对照实验
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fitagent import config, runner, store, tools  # noqa: E402
from fitagent.messages import style  # noqa: E402


def _utf8() -> None:
    """Windows 控制台默认 cp936，中文会乱码；统一改 UTF-8 输出。"""
    for s in (sys.stdout, sys.stderr):
        if s.encoding and s.encoding.lower() not in ("utf-8", "utf8"):
            try:
                s.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _printer(show_args: bool = True):
    """边跑边打，把轨迹的每一步实时打出来 —— 观感和「最后蹦出一个 JSON」完全不同。"""
    def emit(ev: dict) -> None:
        t = ev["type"]
        if t == "start":
            print(f"[模式] {ev['mode']}  [工具] {', '.join(ev['tools']) or '（无）'}")
        elif t == "tool_start":
            args = json.dumps(ev["args"], ensure_ascii=False) if show_args else ""
            print(f"  → 第 {ev['step']} 步 {ev['tool']} {args}")
        elif t == "step":
            s = ev["step"]
            flag = "OK " if s["ok"] else f"ERR({s.get('error_type')})"
            head = (s["observation"] or "").splitlines()[0][:110]
            print(f"     [{flag}] {s['latency_ms']}ms  {head}")
    return emit


def cmd_tools(_args) -> None:
    for spec in tools.TOOL_SPECS:
        fn = spec["function"]
        print(f"\n=== {fn['name']} ===")
        print(fn["description"])
        props = fn["parameters"].get("properties", {})
        for pname, p in props.items():
            print(f"  - {pname}: {p.get('type')}  {p.get('description', '')}")
        print(f"  required: {fn['parameters'].get('required', [])}")


def cmd_ask(args) -> None:
    if args.inject:
        store.set_inject(dict(x.split(":", 1) for x in args.inject.split(",") if ":" in x))
    traj = asyncio.run(runner.ask(args.question, args.mode,
                                  max_steps=args.max_steps, emit=_printer()))
    print(f"\n[答案] {traj.final_answer}")
    print(f"[统计] {len(traj.steps)} 步 / 失败 {sum(1 for s in traj.steps if not s.ok)} 次 "
          f"/ {traj.total_ms}ms / token {traj.total_tokens}")
    if args.save:
        out = config.OUTPUT_DIR / args.save
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[保存] {out}")


def main() -> None:
    _utf8()
    p = argparse.ArgumentParser(prog="cli.py", description="FitAgent 第九周作业")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("tools", help="打印六个工具的 schema")

    a = sub.add_parser("ask", help="问一个问题")
    a.add_argument("question")
    a.add_argument("--mode", default="function_call", choices=list(runner.MODES))
    a.add_argument("--max-steps", type=int, default=8)
    a.add_argument("--inject", default="", help="失败注入，如 daily:timeout,food:exec_error")
    a.add_argument("--save", default="", help="把轨迹存到 outputs/<文件名>")

    e = sub.add_parser("eval", help="跑评测集")
    e.add_argument("--modes", default="function_call,no_tools")
    e.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全部）")
    e.add_argument("--tag", default="run")

    sub.add_parser("selftest", help="判分器自检")

    x = sub.add_parser("exp", help="对照实验")
    x.add_argument("which", default="all", choices=["all", "e1", "e2", "e3", "e4", "e5"])

    args = p.parse_args()

    if args.cmd == "tools":
        cmd_tools(args)
    elif args.cmd == "ask":
        print(f"[消息档位] {style()}  [模型] {config.model()}")
        cmd_ask(args)
    elif args.cmd == "eval":
        from eval.run_eval import main as run_eval
        run_eval(modes=args.modes, limit=args.limit, tag=args.tag)
    elif args.cmd == "selftest":
        from eval.selftest import main as run_selftest
        run_selftest()
    elif args.cmd == "exp":
        from experiments import run_all
        run_all(args.which)


if __name__ == "__main__":
    main()
