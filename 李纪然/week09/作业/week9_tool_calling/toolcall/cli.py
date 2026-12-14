"""命令行入口：单次提问、交互模式、演示模式。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from .agent import Agent
from .llm import LLMClient, LLMConfigError
from .models import LLMModel, ScriptedModel
from .tools import REGISTRY

DEMO_QUESTIONS = [
    "帮我算一下 (12.5 + 3) * 4 等于多少？",
    "2 的 10 次方加上 sqrt(144) 是多少？",
    "现在纽约几点？",
    "30 摄氏度等于多少华氏度？",
    "5 公里等于多少英里？再乘以 2 是多少？",
    "100 除以 7，保留两位小数。",
    "1 除以 0 等于多少？",
]


# --------------------------------------------------------------------------- 颜色


class _Painter:
    def __init__(self, enabled: bool):
        self.enabled = enabled

    def _wrap(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._wrap(text, "1")

    def dim(self, text: str) -> str:
        return self._wrap(text, "2")

    def green(self, text: str) -> str:
        return self._wrap(text, "32")

    def red(self, text: str) -> str:
        return self._wrap(text, "31")

    def yellow(self, text: str) -> str:
        return self._wrap(text, "33")

    def cyan(self, text: str) -> str:
        return self._wrap(text, "36")


def _painter(no_color: bool) -> _Painter:
    enabled = not no_color and sys.stdout.isatty() and not os.getenv("NO_COLOR")
    return _Painter(enabled)


# --------------------------------------------------------------------------- 输出


def print_trace(trace, painter: _Painter, quiet: bool = False) -> None:
    if quiet:
        print(trace.final_answer)
        return

    print()
    print(painter.bold("问：") + trace.question)
    print(painter.dim("─" * 64))
    for step in trace.steps:
        status = painter.green("成功") if step.ok else painter.red(f"失败（{step.error_type}）")
        print(f"{painter.cyan(f'[{step.index}]')} {painter.bold(step.tool)}  {status}  {painter.dim(f'{step.latency_ms} ms')}")
        if step.thought:
            print(painter.dim(f"    模型说明：{step.thought}"))
        print(painter.dim("    参数：") + json.dumps(step.args, ensure_ascii=False))
        print(painter.dim("    观察：") + step.observation.replace("\n", "\n          "))
    if not trace.steps:
        print(painter.dim("（没有调用工具，模型直接回答）"))
    print(painter.dim("─" * 64))
    print(painter.bold("答：") + trace.final_answer.replace("\n", "\n   "))
    print(painter.dim("─" * 64))
    print(
        painter.dim(
            f"{len(trace.steps)} 步 · {trace.duration_ms} ms · "
            f"{trace.usage.get('total', 0)} tokens · {trace.backend}/{trace.model}"
        )
    )
    if trace.stopped_reason != "final":
        print(painter.yellow(f"结束原因：{trace.stopped_reason}"))


def save_trace(trace, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = trace.to_dict() if hasattr(trace, "to_dict") else trace
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def print_tools() -> None:
    for tool in REGISTRY.tools:
        print(f"\n{tool.name}")
        print(f"  {tool.description}")
        print("  参数：")
        for name, rule in tool.parameters.get("properties", {}).items():
            required = "必填" if name in tool.parameters.get("required", []) else "可选"
            print(f"    - {name} ({rule.get('type')}, {required}): {rule.get('description', '')}")
        print(f"  示例：{tool.example}")
    print("\nOpenAI tools JSON：")
    print(json.dumps(REGISTRY.openai_schema(), ensure_ascii=False, indent=2))


# --------------------------------------------------------------------------- 构建


def build_model(args, painter: _Painter):
    if args.offline:
        return ScriptedModel(), "离线演示（脚本化规划器，不是大模型）"

    try:
        client = LLMClient.from_env(model=args.model, base_url=args.base_url)
        return LLMModel(client), f"真实模型 {client.model} @ {client.base_url}"
    except LLMConfigError as exc:
        print(painter.yellow(f"提示：{exc}"), file=sys.stderr)
        print(painter.yellow("自动切换到离线演示模式；配置 API Key 后可让真实模型自主调用工具。"),
              file=sys.stderr)
        return ScriptedModel(), "离线演示（脚本化规划器，不是大模型）"


def _auto_path(prefix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("runs") / f"{prefix}_{stamp}.json"


# --------------------------------------------------------------------------- 主流程


def run_once(question: str, args, painter: _Painter, model=None, banner: str | None = None) -> int:
    if model is None:
        model, banner = build_model(args, painter)
    if banner and not args.quiet and not args.json:
        print(painter.dim(f"模式：{banner}"))

    agent = Agent(model, max_steps=args.max_steps)
    trace = agent.run(question)

    if args.json:
        print(json.dumps(trace.to_dict(), ensure_ascii=False, indent=2))
    else:
        print_trace(trace, painter, quiet=args.quiet)

    if args.save is not None:
        path = Path(args.save) if args.save else _auto_path("run")
        save_trace(trace, path)
        if not args.quiet:
            print(painter.dim(f"轨迹已保存：{path}"), file=sys.stderr if args.json else sys.stdout)

    return 0 if trace.stopped_reason == "final" else 1


def run_demo(args, painter: _Painter) -> int:
    model, banner = build_model(args, painter)
    if not args.quiet and not args.json:
        print(painter.bold("第九周作业 · 工具调用演示"))
        print(painter.dim(f"模式：{banner}"))
        print(painter.dim("覆盖：数学计算、时区时间、单位换算、多步依赖、错误恢复"))

    traces = []
    for index, question in enumerate(DEMO_QUESTIONS, start=1):
        if not args.quiet and not args.json:
            print(painter.dim(f"\n{'=' * 20} 演示 {index}/{len(DEMO_QUESTIONS)} {'=' * 20}"))
        trace = Agent(model, max_steps=args.max_steps).run(question)
        traces.append(trace)
        if not args.json:
            print_trace(trace, painter, quiet=args.quiet)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "backend": banner,
        "questions": [t.to_dict() for t in traces],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))

    path = Path(args.save) if args.save else _auto_path("demo")
    save_trace(payload, path)
    if not args.quiet:
        print(painter.dim(f"\n演示轨迹已保存：{path}"), file=sys.stderr if args.json else sys.stdout)
    return 0


def run_chat(args, painter: _Painter) -> int:
    model, banner = build_model(args, painter)
    print(painter.bold("交互模式") + painter.dim(f"（{banner}）"))
    print(painter.dim("输入问题回车；:tools 查看工具；:quit 退出。"))
    agent = Agent(model, max_steps=args.max_steps)
    while True:
        try:
            question = input(painter.cyan("你 > ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question in {":quit", ":exit", "quit", "exit", "退出"}:
            return 0
        if question == ":tools":
            print_tools()
            continue
        trace = agent.run(question)
        print_trace(trace, painter, quiet=args.quiet)
        if args.save is not None:
            path = Path(args.save) if args.save else _auto_path("chat")
            save_trace(trace, path)
            print(painter.dim(f"轨迹已保存：{path}"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="week9-tool-calling",
        description="第九周作业：自定义工具 + Function Calling 循环（零第三方依赖）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python main.py \"(12.5+3)*4 等于多少？\" --offline\n"
            "  python main.py \"现在纽约几点？\" --offline\n"
            "  python main.py --demo --offline\n"
            "  LLM_API_KEY=sk-xxx python main.py \"5 公里等于多少英里？\"\n"
        ),
    )
    parser.add_argument("question", nargs="?", help="要问的问题；省略时进入 --chat 或打印帮助")
    parser.add_argument("--offline", action="store_true", help="强制使用离线脚本规划器（不需要 API Key）")
    parser.add_argument("--model", help="模型名，默认读 LLM_MODEL 或 deepseek-chat")
    parser.add_argument("--base-url", help="OpenAI 兼容接口地址，默认读 LLM_BASE_URL")
    parser.add_argument("--max-steps", type=int, default=6, help="最多工具调用次数（默认 6）")
    parser.add_argument("--demo", action="store_true", help="依次运行 7 个演示问题")
    parser.add_argument("--chat", action="store_true", help="交互式问答")
    parser.add_argument("--json", action="store_true", help="输出完整轨迹 JSON")
    parser.add_argument("--save", nargs="?", const="", metavar="PATH", help="保存轨迹 JSON；省略 PATH 则存到 runs/")
    parser.add_argument("--quiet", action="store_true", help="只输出最终回答")
    parser.add_argument("--no-color", action="store_true", help="关闭 ANSI 颜色")
    parser.add_argument("--list-tools", action="store_true", help="打印工具 schema 后退出")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    painter = _painter(args.no_color)

    if args.list_tools:
        print_tools()
        return 0

    if args.max_steps < 0:
        print("--max-steps 不能为负数", file=sys.stderr)
        return 2

    if args.demo:
        return run_demo(args, painter)
    if args.chat:
        return run_chat(args, painter)
    if args.question:
        return run_once(args.question, args, painter)

    print("第九周作业 · 自定义工具 + 大模型 Function Calling")
    print("用法：python main.py \"你的问题\" [--offline]\n")
    print("常用：python main.py --demo --offline")
    print("      python main.py --chat --offline")
    print("      python main.py --list-tools")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
