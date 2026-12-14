"""真实 CLI 工具程序；也可手动在终端调用。"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_app.tools import dispatch


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--text", required=True)
    p.add_argument("--decoder", choices=("linear", "crf"), default="linear")
    p = sub.add_parser("schema")
    p.add_argument("--event-type", default="")
    p = sub.add_parser("search")
    p.add_argument("--query", required=True)
    p.add_argument("--k", type=int, default=3)
    p = sub.add_parser("compare")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    args = parser.parse_args()
    name, params = {
        "extract": ("extract_events", {"text": getattr(args, "text", ""), "decoder": getattr(args, "decoder", "linear")}),
        "schema": ("get_event_schema", {"event_type": getattr(args, "event_type", "")}),
        "search": ("search_similar_events", {"query": getattr(args, "query", ""), "k": getattr(args, "k", 3)}),
        "compare": ("compare_texts", {"a": getattr(args, "a", ""), "b": getattr(args, "b", "")}),
    }[args.command]
    print(json.dumps(dispatch(name, params), ensure_ascii=False))


if __name__ == "__main__":
    main()
