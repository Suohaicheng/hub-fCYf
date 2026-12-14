# agent.py
# 单文件版：自己设计工具 + 让大模型完成工具调用
# 兼容 OpenAI / DeepSeek / Ollama / vLLM 等 OpenAI 兼容接口
#
# 安装依赖:  pip install openai
# 运行:      python agent.py

import json
import ast
import operator
import datetime
from openai import OpenAI

# =========================================================
# 1. 工具函数实现
# =========================================================

# ---------- 安全计算器（用 ast 白名单，不用裸 eval） ----------
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}

def _eval_node(node):
    if isinstance(node, ast.Constant):        # py>=3.8
        return node.value
    if isinstance(node, ast.Num):             # py<3.8 兼容
        return node.n
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("不支持的表达式")

def calculator(expression: str) -> str:
    """安全计算数学表达式，如 '(3+5)*2**3'"""
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval_node(tree.body))
    except Exception as e:
        return f"计算错误: {e}"


# ---------- 当前时间 ----------
def get_current_time(fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    """返回当前日期时间"""
    return datetime.datetime.now().strftime(fmt)


# ---------- 字符串处理 ----------
def string_ops(text: str, op: str = "upper") -> str:
    """对字符串做 upper/lower/reverse/len 操作"""
    if op == "upper":
        return text.upper()
    if op == "lower":
        return text.lower()
    if op == "reverse":
        return text[::-1]
    if op == "len":
        return str(len(text))
    return f"未知操作: {op}"


# ---------- 单位换算 ----------
def unit_convert(value: float, from_unit: str, to_unit: str) -> str:
    """长度换算：m/km/cm/mile/inch"""
    to_m = {"m": 1, "km": 1000, "cm": 0.01, "mile": 1609.344, "inch": 0.0254}
    if from_unit not in to_m or to_unit not in to_m:
        return f"不支持的单位，可选: {list(to_m)}"
    return f"{value * to_m[from_unit] / to_m[to_unit]:.6g} {to_unit}"


# =========================================================
# 2. 工具注册表（名字 -> 函数 + JSON Schema）
# =========================================================
TOOL_REGISTRY = {
    "calculator": {
        "fn": calculator,
        "schema": {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "计算数学表达式，支持 + - * / ** % 和括号",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "数学表达式，如 (3+5)*2",
                        }
                    },
                    "required": ["expression"],
                },
            },
        },
    },
    "get_current_time": {
        "fn": get_current_time,
        "schema": {
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "获取当前日期时间",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    },
    "string_ops": {
        "fn": string_ops,
        "schema": {
            "type": "function",
            "function": {
                "name": "string_ops",
                "description": "字符串处理：upper/lower/reverse/len",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "要处理的文本"},
                        "op": {
                            "type": "string",
                            "enum": ["upper", "lower", "reverse", "len"],
                        },
                    },
                    "required": ["text"],
                },
            },
        },
    },
    "unit_convert": {
        "fn": unit_convert,
        "schema": {
            "type": "function",
            "function": {
                "name": "unit_convert",
                "description": "长度单位换算（m/km/cm/mile/inch）",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number", "description": "数值"},
                        "from_unit": {"type": "string", "description": "源单位"},
                        "to_unit": {"type": "string", "description": "目标单位"},
                    },
                    "required": ["value", "from_unit", "to_unit"],
                },
            },
        },
    },
}


def get_tool_schemas():
    return [v["schema"] for v in TOOL_REGISTRY.values()]


def execute_tool(name: str, args: dict) -> str:
    if name not in TOOL_REGISTRY:
        return f"未知工具: {name}"
    try:
        return str(TOOL_REGISTRY[name]["fn"](**args))
    except Exception as e:
        return f"工具执行失败: {e}"


# =========================================================
# 3. 大模型客户端 & 主循环
# =========================================================
client = OpenAI(
    api_key="sk-xxx",                       # 按需修改
    base_url="https://api.deepseek.com",    # 按需修改；Ollama 用 http://localhost:11434/v1
)
MODEL = "deepseek-chat"

SYSTEM_PROMPT = (
    "你是一个会使用工具的助手。遇到计算、时间、字符串处理、单位换算时，"
    "必须调用工具而不是自己猜。工具结果返回后再回答用户。"
)


def chat(user_input: str, max_rounds: int = 5) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]
    tools = get_tool_schemas()

    for _ in range(max_rounds):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0,
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        # 没有工具调用 → 直接返回最终答案
        if not msg.tool_calls:
            return msg.content or ""

        # 依次执行每个工具调用
        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            print(f"[工具调用] {name}({args})")
            result = execute_tool(name, args)
            print(f"[工具结果] {result}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    return "达到最大轮数，未得到最终答复。"


# =========================================================
# 4. 入口
# =========================================================
if __name__ == "__main__":
    print("输入问题开始对话，输入 exit / quit 退出。")
    while True:
        try:
            q = input("\n用户: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        print("助手:", chat(q))
