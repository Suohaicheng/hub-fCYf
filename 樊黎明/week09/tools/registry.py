"""
工具注册表：一处定义 schema，三处（Function Call / CLI / MCP）共用。

为什么集中在一处：
  三种接入方式如果各写一份工具定义，就会出现「FC 里叫 predict_similarity、
  CLI 里叫 sim、MCP 里叫 compare-text」这种漂移，学生对比时完全对不上。
  工具名、参数名、返回结构在这里定一次，之后三种包装只是「怎么把它们暴露出去」。

工具描述（description）不是写给老师看的，是写给模型看的：
模型完全靠它决定调哪个工具。描述写得含糊，选错工具就是必然结果——
这一点在课上要用「删掉某句描述后工具选择变差」的对照实验演示。
"""

from . import calc, similarity

# ---------------------------------------------------------------- 工具实现

TOOL_IMPLS = {
    "calculate": calc.calculate,
    "predict_similarity": similarity.predict_similarity,
}

# ---------------------------------------------------------------- Schema 定义

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算算术表达式并返回结果。涉及加减乘除、百分比、括号运算时必须调用，"
                           "不要心算。表达式只能包含数字、空格与 + - * / ( ) . %，例如 5+3。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "算术表达式，如 5+3 或 (12.5*4)/2"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_similarity",
            "description": "判断两段文本的语义相似度（0~1），并按训练好的阈值给出 0/1 判定。"
                           "适合比较两个标题、两段描述是否在说同一件事；不用于数值计算或事实核验。",
            "parameters": {
                "type": "object",
                "properties": {
                    "sentence_a": {"type": "string", "description": "第一段文本"},
                    "sentence_b": {"type": "string", "description": "第二段文本"},
                },
                "required": ["sentence_a", "sentence_b"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]


def get_specs(names: list[str] | None = None) -> list[dict]:
    """取工具的 schema。传 names 可以只暴露一部分（用来演示「去掉一个工具它会怎么坏」）。"""
    if not names:
        return TOOL_SPECS
    wanted = set(names)
    return [s for s in TOOL_SPECS if s["function"]["name"] in wanted]


def get_python_schema() -> list[dict]:
    """
    CLI 模式用：只要参数名和是否必填，不需要 OpenAI 那一层 type/function 包装。
    这个「同一份定义、两种视图」正是三种接入方式能共存的根基。
    """
    out = []
    for s in TOOL_SPECS:
        fn = s["function"]
        out.append({
            "name": fn["name"],
            "description": fn["description"],
            "params": fn["parameters"]["properties"],
            "required": fn["parameters"].get("required", []),
        })
    return out


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次接口报错就把整条 Agent 循环打断，学生看不到「失败后怎么恢复」。
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    try:
        return impl(**args)
    except TypeError as e:
        return {"ok": False, "content": f"参数不匹配：{e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:  # 兜底，保证循环不断
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
