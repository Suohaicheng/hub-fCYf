"""OpenAI 兼容的工具声明和本地调用分发。"""

import json

if __package__:
    from .matching import TOOL_DESCRIPTION, TOOL_NAME, MatchResult, match_texts
else:
    from matching import TOOL_DESCRIPTION, TOOL_NAME, MatchResult, match_texts

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": TOOL_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "sentence1": {"type": "string", "description": "第一段文本"},
                    "sentence2": {"type": "string", "description": "第二段文本"},
                },
                "required": ["sentence1", "sentence2"],
                "additionalProperties": False,
            },
        },
    }
]


def dispatch_tool_calls(tool_calls: object) -> list[MatchResult]:
    """处理工具调用消息中的 tool_calls 列表，按顺序返回结果。"""
    if not isinstance(tool_calls, list) or not tool_calls:
        raise ValueError("tool_calls 必须是非空列表")

    results = []
    for index, call in enumerate(tool_calls, start=1):
        if not isinstance(call, dict) or call.get("type") != "function":
            raise ValueError(f"第 {index} 条工具调用缺少有效的 function 类型")
        function = call.get("function")
        if not isinstance(function, dict) or function.get("name") != TOOL_NAME:
            raise ValueError(f"第 {index} 条工具调用的名称无效，应为 {TOOL_NAME}")
        raw_arguments = function.get("arguments")
        if not isinstance(raw_arguments, str) or not raw_arguments.strip():
            raise ValueError(f"第 {index} 条工具调用的 arguments 为空或类型错误")
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {index} 条工具调用的 arguments 不是有效 JSON：{exc.msg}") from exc
        if not isinstance(arguments, dict) or arguments.keys() != {"sentence1", "sentence2"}:
            raise ValueError(f"第 {index} 条工具调用需要 sentence1 和 sentence2 两个参数")
        results.append(match_texts(arguments["sentence1"], arguments["sentence2"]))
    return results
