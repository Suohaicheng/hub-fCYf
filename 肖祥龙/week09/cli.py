"""通过命令行调用文本匹配工具。"""

import argparse
import json
import sys
from contextlib import redirect_stdout

if __package__:
    from .matching import TOOL_DESCRIPTION, match_texts
else:
    from matching import TOOL_DESCRIPTION, match_texts


def main() -> int:
    parser = argparse.ArgumentParser(description=TOOL_DESCRIPTION)
    parser.add_argument("sentence1", help="第一段文本")
    parser.add_argument("sentence2", help="第二段文本")
    args = parser.parse_args()

    try:
        with redirect_stdout(sys.stderr):
            result = match_texts(args.sentence1, args.sentence2)
    except Exception as exc:
        print(f"文本匹配失败：{exc}", file=sys.stderr)
        return 1

    # JSON 保持 ASCII 兼容，使用重定向时同样可按 UTF-8 读取。
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
