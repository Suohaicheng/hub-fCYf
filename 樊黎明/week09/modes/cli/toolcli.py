"""
命令行工具本体：把 registry 里的两个工具做成子命令。

这个文件可以**脱离 Agent 单独使用**，这一点很重要：
学生可以先用终端亲自敲一遍，确认工具真的能返回数据，再去看 Agent 怎么调它。
否则「工具」永远是个黑盒。
"""

import argparse
import json
import sys
from pathlib import Path

# 允许直接 `python toolcli.py` 运行（此时没有包上下文，需要手动加路径）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools import registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="toolcli",
        description="工具命令行。Agent 走 CLI 模式时，它拼的就是这里的命令。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("calc", help="算术计算（调用系统自带计算器）")
    p.add_argument("--expression", required=True)

    # 命令行用 --a/--b 更好敲，dest 必须写成工具的真参数名
    p = sub.add_parser("sim", help="文本语义相似度")
    p.add_argument("--a", dest="sentence_a", required=True)
    p.add_argument("--b", dest="sentence_b", required=True)

    args = parser.parse_args()
    params = {k: v for k, v in vars(args).items() if k != "command"}

    # 子命令名 → 工具名。命令行用短名（calc）便于手敲，
    # 但内部仍映射到统一工具名，保证和另外两种接入方式叫的一致。
    impl_name = {
        "calc": "calculate",
        "sim": "predict_similarity",
    }[args.command]

    result = registry.dispatch(impl_name, params)
    print(result.get("content", ""))
    if not result.get("ok"):
        print(f"\n[失败] error_type={result.get('error_type')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
