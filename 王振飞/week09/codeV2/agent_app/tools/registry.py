"""工具清单、模型可见的参数描述和统一调度。"""

import time

from agent_app.tool_result import failure
from .event import extract_events, get_event_schema
from .retrieval import search_similar_events, compare_texts

IMPLEMENTATIONS = {
    "extract_events": extract_events,
    "get_event_schema": get_event_schema,
    "search_similar_events": search_similar_events,
    "compare_texts": compare_texts,
}

SCHEMAS = [
    {"name": "extract_events", "description": "对金融公告原文调用 week07 BERT 模型抽取事件、触发词、角色论元及复核提示。分析公告事实时先用它。",
     "properties": {"text": {"type": "string", "description": "公告原文，最多 2000 字"},
                    "decoder": {"type": "string", "enum": ["linear", "crf"], "description": "默认 linear"}}, "required": ["text"]},
    {"name": "get_event_schema", "description": "查询 week07 金融事件类型和允许的角色；只在需要核对类型或字段时使用。",
     "properties": {"event_type": {"type": "string", "description": "可选；为空返回全部类型"}}, "required": []},
    {"name": "search_similar_events", "description": "从固定的本地历史公告样本检索词面相似记录；仅当用户要求查类似公告时使用。",
     "properties": {"query": {"type": "string", "description": "待检索的公告句子"},
                    "k": {"type": "integer", "description": "返回 1～5 条，默认 3"}}, "required": ["query"]},
    {"name": "compare_texts", "description": "比较两段公告文字的词面重叠程度；不能证明是同一事件。",
     "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["a", "b"]},
]


def openai_specs():
    return [{"type": "function", "function": {"name": item["name"], "description": item["description"],
            "parameters": {"type": "object", "properties": item["properties"], "required": item["required"],
                           "additionalProperties": False}}} for item in SCHEMAS]


def dispatch(name, args):
    started = time.perf_counter()
    fn = IMPLEMENTATIONS.get(name)
    if fn is None:
        result = failure("unknown_tool", f"未知工具：{name}")
    elif not isinstance(args, dict):
        result = failure("invalid_args", "工具参数必须为对象")
    else:
        try:
            result = fn(**args)
        except (TypeError, ValueError) as exc:
            result = failure("invalid_args", str(exc))
        except Exception as exc:
            result = failure("exec_error", f"{type(exc).__name__}: {exc}")
    result["latency_ms"] = round((time.perf_counter() - started) * 1000)
    return result
