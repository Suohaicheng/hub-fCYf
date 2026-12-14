"""
命令行工具本体：把 registry 里的六个工具做成子命令。

这个文件可以**脱离 Agent 单独敲**，这一点很重要：
先用终端亲自确认「工具真的能返回数据」，再看 Agent 怎么调它，
工具才不是黑盒。

约定：业务失败时退出码非 0，并把 error_type=empty|exec_error|timeout
打到 stderr。命令行接法靠它还原失败类型——子进程只能靠退出码和输出交流。
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from tools import registry  # noqa: E402

SUBCOMMAND_TO_TOOL = {
    "time": "get_current_time",
    "calc": "calculate",
    "unit": "convert_unit",
    "weather": "get_weather",
    "fx": "convert_currency",
    "todo": "manage_todos",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolcli",
        description="工具命令行。Agent 走命令行接法时，拼的就是这里的子命令。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("time", help="当前时间 / 相对日期")
    # 命令行用 --timezone 更好敲，但 dest 得写工具的真参数名 timezone_name；
    # 这一层没有 schema 帮忙映射，名字对不上就会在 dispatch 时报参数不匹配。
    p.add_argument("--timezone", dest="timezone_name", default="Asia/Shanghai")
    p.add_argument("--offset-days", dest="offset_days", type=int, default=0)

    p = sub.add_parser("calc", help="数学表达式求值")
    p.add_argument("--expression", required=True)

    p = sub.add_parser("unit", help="单位换算")
    p.add_argument("--value", type=float, required=True)
    p.add_argument("--from-unit", required=True)
    p.add_argument("--to-unit", required=True)

    p = sub.add_parser("weather", help="天气查询")
    p.add_argument("--city", required=True)
    p.add_argument("--days", type=int, default=3)

    p = sub.add_parser("fx", help="汇率换算")
    p.add_argument("--amount", type=float, required=True)
    # 命令行用 --from/--to 更好敲，但 dest 必须写成工具的真参数名；
    # 这一层没有 schema 帮忙做映射，名字对不上就会在 dispatch 时报参数不匹配。
    p.add_argument("--from", dest="from_currency", required=True)
    p.add_argument("--to", dest="to_currency", required=True)
    p.add_argument("--date", default="")

    p = sub.add_parser("todo", help="待办清单")
    p.add_argument("--action", required=True,
                   choices=["add", "list", "done", "remove", "clear"])
    p.add_argument("--text", default="")
    p.add_argument("--todo-id", dest="todo_id", type=int, default=None)
    p.add_argument("--status", default="all")
    p.add_argument("--due", default="")
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--limit", type=int, default=20)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    tool_name = SUBCOMMAND_TO_TOOL[args.command]

    params = {k: v for k, v in vars(args).items() if k != "command"}
    # 只把用户真的给了的值传下去：todo 的 text/due 留空要按「没给」处理，
    # 否则 add 的校验会看不懂「空字符串」和「没传」的区别。
    params = {k: v for k, v in params.items() if v not in ("", None)}

    result = registry.dispatch(tool_name, params)
    print(result.get("content", ""))
    if not result.get("ok"):
        print(f"\n[失败] error_type={result.get('error_type')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
