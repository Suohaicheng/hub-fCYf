"""
工具注册表：一处定义 schema，三种接法（函数调用 / 命令行 / 跨进程）共用。

为什么要集中：
  三种接法各写一份工具定义，就会出现「函数调用里叫 get_weather、
  命令行里叫 weather、MCP 里叫 weather_query」这种漂移，
  对比实验直接对不上号。名字、参数、描述在这里定一次。

工具描述不是注释，是写给模型看的提示词——模型完全靠它决定调哪个工具。
所以每条描述都写了「什么时候用它」以及「什么时候不该用它」：
只写「能干什么」时，模型很容易拿天气工具去查历史气温。
"""

from . import calc, clock, currency, todo as todo_tool, units, weather

TOOL_IMPLS = {
    "get_current_time": clock.get_current_time,
    "calculate": calc.calculate,
    "convert_unit": units.convert_unit,
    "get_weather": weather.get_weather,
    "convert_currency": currency.convert_currency,
    "manage_todos": todo_tool.manage_todos,
}

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": (
                "查询当前日期时间，或计算相对今天的某一天（明天、上周、7 天后）。"
                "只要问题里出现「现在」「今天」「明天」「这几天」这类相对时间，先用它拿到准确的"
                "日期再往下做；不要凭记忆回答今天是几号。"
                "不负责历史事件的具体时刻，也不做日期加减以外的推算。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone_name": {
                        "type": "string",
                        "description": "IANA 时区名，如 Asia/Shanghai、America/New_York；"
                                       "也接受「北京时间」。默认 Asia/Shanghai。",
                    },
                    "offset_days": {
                        "type": "integer",
                        "description": "相对今天的天数偏移：明天传 1，昨天传 -1，不偏移传 0。",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "对数学表达式求值，支持 + - * / // % **、括号和 sqrt/abs/round/min/max/"
                "log/exp 等函数。凡是需要精确算数的地方都用它，不要心算。"
                "它不做单位换算（用 convert_unit）、不做汇率换算（用 convert_currency）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "纯数学表达式，如 (128*3-24)/4 或 sqrt(16)+2**3；不要带等号、中文或单位。",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_unit",
            "description": (
                "同一量纲内的单位换算：长度、质量、数据量、时间、速度、面积、温度。"
                "支持中文单位名（米、公里、磅、摄氏度）和符号（km、lb、C）。"
                "不换货币——货币有实时汇率，要用 convert_currency。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "要换算的数值"},
                    "from_unit": {"type": "string", "description": "源单位，如 km、公里、摄氏度"},
                    "to_unit": {"type": "string", "description": "目标单位，如 mi、英里、华氏度"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "查询某个城市当前的天气和未来 1-7 天预报（气温、湿度、风速、降水概率）。"
                "问「今天冷不冷」「明天要带伞吗」这类问题用它。"
                "它只给预报，不给历史天气；也不做空气质量、紫外线、潮汐。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，中文即可，如 杭州、北京；同名地名可加省份"},
                    "days": {"type": "integer", "description": "预报天数 1-7，默认 3"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": (
                "按最新或指定日期的参考汇率换算货币金额。问「多少人民币合多少美元」用它。"
                "结果是欧洲央行参考汇率，不含手续费；回答时要说明这一点。"
                "不做加密货币、不做银行牌价。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "金额，必须大于 0"},
                    "from_currency": {"type": "string", "description": "3 位货币代码，如 CNY"},
                    "to_currency": {"type": "string", "description": "3 位货币代码，如 USD"},
                    "date": {"type": "string", "description": "可选，YYYY-MM-DD；留空表示最新汇率"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_todos",
            "description": (
                "管理本地待办清单。action=add 新增（需要 text）；list 查看（可按 status 过滤）；"
                "done 标记完成、remove 删除（都需要 todo_id，编号来自 list 或 add 的返回）；"
                "clear 清空（必须 confirm=true）。"
                "这是会改变数据的操作：add 之前先想清楚是否重复，done/remove 之前先 list 拿编号。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "list", "done", "remove", "clear"],
                        "description": "要执行的操作",
                    },
                    "text": {"type": "string", "description": "action=add 时的待办内容"},
                    "todo_id": {"type": "integer", "description": "action=done/remove 时的待办编号"},
                    "status": {
                        "type": "string",
                        "enum": ["all", "open", "done"],
                        "description": "action=list 时的过滤条件，默认 all",
                    },
                    "due": {"type": "string", "description": "可选截止日期，YYYY-MM-DD"},
                    "confirm": {"type": "boolean", "description": "action=clear 时必须为 true"},
                    "limit": {"type": "integer", "description": "list 最多返回多少条，默认 20"},
                },
                "required": ["action"],
            },
        },
    },
]

TOOL_NAMES = [spec["function"]["name"] for spec in TOOL_SPECS]


def get_specs(names: list | None = None) -> list:
    """取工具 schema。传 names 可以只暴露一部分，用来演示「少给一个工具会怎么坏」。"""
    if not names:
        return TOOL_SPECS
    wanted = set(names)
    return [s for s in TOOL_SPECS if s["function"]["name"] in wanted]


def get_python_schema() -> list:
    """
    命令行接法用：只要参数名和是否必填，不需要 OpenAI 那层 type/function 包装。
    同一份定义、两种视图，是三种接法能共存的根基。
    """
    out = []
    for spec in TOOL_SPECS:
        fn = spec["function"]
        out.append(
            {
                "name": fn["name"],
                "description": fn["description"],
                "params": fn["parameters"]["properties"],
                "required": fn["parameters"].get("required", []),
            }
        )
    return out


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也变成结构化结果，
    否则一次参数打错就会把整条 Agent 循环打断，看不到「失败后怎么恢复」。
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {
            "ok": False,
            "content": (
                f"【工具不存在】没有名为 {name} 的工具。"
                f"可用工具：{', '.join(TOOL_NAMES)}。"
                "请从上面选一个，不要重复调用不存在的名字。"
            ),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }

    if args is None:
        args = {}
    if not isinstance(args, dict):
        return {
            "ok": False,
            "content": f"【参数错误】参数必须是一个 JSON 对象，收到 {type(args).__name__}。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }

    try:
        return impl(**args)
    except TypeError as e:
        # 只有「调用签名对不上」才算参数错误。工具内部自己抛的 TypeError
        # （比如把字符串当数字算）是工具缺陷，混进来会让模型收到错的下一步建议。
        msg = str(e)
        is_signature = any(k in msg for k in ("argument", "keyword", "positional"))
        if not is_signature:
            return {
                "ok": False,
                "content": (
                    f"【工具异常】{name} 执行时抛出 TypeError: {e}。"
                    "这是工具自身的问题，不代表数据不存在；不要据此编造结果，"
                    "可以换一个工具或如实告知用户。"
                ),
                "error_type": "exec_error",
                "latency_ms": 0,
                "data": None,
            }

        # 参数名对不上 / 多了少了。必须把签名告诉模型，否则它会原样重发。
        import inspect

        params = [
            p.name
            for p in inspect.signature(impl).parameters.values()
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        ]
        return {
            "ok": False,
            "content": (
                f"【参数错误】{name} 不接受这些参数：{e}。"
                f"该工具接受的参数：{', '.join(params)}。"
                "请按工具定义重新调用，不要带上多余的字段。"
            ),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "content": (
                f"【工具异常】{name} 执行时抛出 {type(e).__name__}: {e}。"
                "这是工具自身的问题，不代表数据不存在；不要据此编造结果。"
            ),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
