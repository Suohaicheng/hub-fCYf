"""命令行入口：python main.py '问题' --mode mcp。"""
import argparse
import asyncio
import json

from agent_app.modes import run_mode


def main():
    parser = argparse.ArgumentParser(description="金融公告 Agent")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=("function_call", "cli", "mcp"), default="function_call")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    def emit(event):
        if not args.json and event["type"] == "step":
            step = event["step"]
            print(f"[{step['step']}] {step['tool']} {step['args']} -> {step['observation'][:250]}")
    try:
        result = asyncio.run(run_mode(args.question, args.mode, max_steps=args.max_steps, emit=emit))
    except Exception as exc:
        parser.exit(1, f"运行失败：{type(exc).__name__}: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else "\n" + result["final_answer"])


if __name__ == "__main__":
    main()
