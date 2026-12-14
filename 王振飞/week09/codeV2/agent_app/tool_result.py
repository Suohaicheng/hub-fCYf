"""统一的工具结果：业务工具只返回内容，传输层只负责搬运。"""

import json


def success(data, source):
    return {
        "ok": True,
        "error_type": None,
        "content": json.dumps({"source": source, **data}, ensure_ascii=False),
    }


def failure(error_type, message):
    return {"ok": False, "error_type": error_type, "content": message}
