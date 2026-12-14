"""独立计算命令行，例如：python calculator/toolcli.py add --a 3 --b 5。

stdout 始终只输出一个 JSON 对象，父进程可以直接解析；成功退出码 0，失败退出码 1。
它只运行一次指定运算，不会自行请求模型，也不直接保存 Agent 轨迹。
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calculator.tools import dispatch, tool_specs


class Parser(argparse.ArgumentParser):
    """把默认的“打印用法并退出”改为异常，统一转换为可解析的 JSON 错误。"""
    def error(self, message):
        raise ValueError(message)


def main(argv=None):
    """解析子命令与数字参数，调用公共工具层，最后输出一次结果。

    argv=None 时读取进程命令行；显式传入列表可用于测试或其他 Python 调用。
    """
    try:
        # 禁用默认帮助输出，保证父进程读取到的 stdout 始终遵守单个 JSON 的约定。
        parser = Parser(description="计算器 CLI", add_help=False)
        commands = parser.add_subparsers(dest="operation", required=True, parser_class=Parser)
        # 子命令和必填参数从同一份 schema 生成，新增运算后无需另写一份 CLI 参数表。
        for spec in tool_specs():
            fn = spec["function"]
            command = commands.add_parser(fn["name"], add_help=False)
            for parameter in fn["parameters"]["required"]:
                command.add_argument(f"--{parameter}", type=float, required=True)
        args = vars(parser.parse_args(argv))
        # operation 是分派目标，其余键值直接对应函数参数，例如 {'a': 3.0, 'b': 5.0}。
        operation = args.pop("operation")
        result = {**dispatch(operation, args), "operation": operation}
    except ValueError as exc:
        result = {"ok": False, "value": None, "error": f"命令参数错误：{exc}", "latency_ms": 0}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
