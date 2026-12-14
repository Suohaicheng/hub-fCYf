"""ReAct 主循环 —— 整份作业的心脏。

循环只有四步：想 → 做 → 看 → 再想，直到模型不再要工具。
「谁决定下一步调什么」的答案是：**模型看着已经拿到的结果当场决定**，
不是我们写死的 if/else。循环本身只是几十行代码，聪明的是里面那个决定。

三种接入方式（Function Calling / CLI / MCP）共用这一个循环，
差别只在 ToolProvider 的两个方法：工具清单怎么给、一次调用怎么执行。
"""
from __future__ import annotations

import json
import time
from typing import Callable, Protocol

from . import llm, store
from .trajectory import Step, Trajectory

# ---------------------------------------------------------------- 系统提示词

SYSTEM_PROMPT = """你是一名个人健康数据助手，可以调用工具查询用户本人的真实记录。

今天的日期是 {today}（{weekday}）。数据只到 {data_as_of}。
用户说「今天」「昨天」「上周」「这个月」这类相对时间时，必须先按上面的日期换算成
YYYY-MM-DD 再传给工具 —— 你无法从训练数据里知道今天是几号。

工作原则：
1. 任何具体数字（体重、体脂率、心率、热量、步数）都必须来自工具返回，绝不凭记忆或推测回答。
2. 工具说「暂无数据」时，如实告诉用户查不到以及可能原因；不要用别的日子的数字顶替，
   也不要「估算一个大概」。
3. 需要多个信息才能回答时，分步调用，每一步只做一件事。
4. 同一个调用连续失败两次就停下来，换参数或换工具，不要原样重试。
5. 涉及 BMI、热量缺口、平均值这类计算，一律调用计算工具，不要自己心算。
6. 你只能读数据、不能改数据；不做医疗诊断、不做健康/投资建议、不承诺结果。

当前最多允许 {max_steps} 步工具调用，请用最少的步骤解决问题。"""


# ---------------------------------------------------------------- 工具接入契约


class ToolProvider(Protocol):
    """接入方契约。三种实现各自完成，循环只认这两个方法。"""

    name: str

    def openai_tools(self) -> list[dict]:
        """返回给模型的工具清单（OpenAI tools 格式）。"""
        ...

    async def call(self, tool_name: str, args: dict) -> dict:
        """执行一次调用，返回 {ok, content, error_type, latency_ms, data}。"""
        ...


Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


class NoToolProvider:
    """不给工具的对照组。

    它的作用不是演示，而是给曲线一个起点：
    「同一个模型、同一个问题，不接工具能拿多少分」。没有这个数，
    「接上工具后涨了多少」就无从谈起。
    """

    name = "no_tools"

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {"ok": False, "content": "当前没有可用工具", "error_type": "exec_error",
                "latency_ms": 0, "data": None}


# ---------------------------------------------------------------- 主循环


async def run_agent(question: str, provider: ToolProvider, *,
                    max_steps: int = 8, emit: Emit | None = None) -> Trajectory:
    """跑一次完整的 Agent 问答，返回可评测的轨迹。"""
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    anchor = store.today_anchor()
    weekdays = "一二三四五六日"
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            today=anchor.isoformat(),
            weekday="星期" + weekdays[anchor.weekday()],
            data_as_of=store.data_as_of(),
            max_steps=max_steps,
        )},
        {"role": "user", "content": question},
    ]
    tools = provider.openai_tools()
    emit({"type": "start", "mode": provider.name, "question": question,
          "tools": [t.get("function", {}).get("name", t.get("name")) for t in tools]})

    usage_total = {"prompt": 0, "completion": 0}
    step_no = 0

    while step_no < max_steps:
        msg, usage = llm.chat(messages, tools=tools)
        for k in usage_total:
            usage_total[k] += usage.get(k, 0)

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # 没有工具调用 = 模型认为可以收尾了。这是唯一的收尾信号，
            # 不是靠它说一句「我答完了」。
            traj.final_answer = (msg.content or "").strip()
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage_total
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 坑 1 的正确写法：一条 assistant 消息里可能带多个 tool_call，
        # 必须先把它**整体**回填一次，再按 id 逐条追加 tool 结果。
        # 顺序错了（先追结果、或只回填一条），下一次请求直接 400。
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name,
                                 "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            # 坑 2：arguments 是字符串，且偶尔不是合法 JSON（断尾、多逗号）。
            # 这不是罕见故障，是长尾的常态。解析失败要当「参数错误」喂回去，
            # 而不是让进程崩掉。
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    raise ValueError("参数不是 JSON 对象")
                parse_err = ""
            except (json.JSONDecodeError, ValueError) as e:
                args = {}
                parse_err = str(e)

            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": args, "raw_args": raw_args})

            if parse_err:
                res = {"ok": False, "latency_ms": 0, "error_type": "param_error",
                       "content": f"【参数错误】{name} 的参数不是合法 JSON（{parse_err}）。\n"
                                  f"收到：{raw_args}\n"
                                  f"下一步：按工具 schema 重新输出一个合法 JSON 对象，"
                                  f"字符串要加双引号，不要有尾随逗号。"}
            else:
                res = await provider.call(name, args)

            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),   # ReAct 的 Thought
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=usage,
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,                # id 必须对上，对不上下一轮就 400
                "content": res.get("content", ""),     # 只有纯文本能过去：结构化的 ok 出不了这条消息
            })

        if step_no >= max_steps:
            break

    # 坑 3：步数用尽。直接掐断的话，这道题等于作废（只吐一句「已达到最大步数」）。
    # 正确做法是再给一次「只准说话、不准调工具」的机会，把已有观察整理成答案。
    traj.final_answer = _forced_summary(messages, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.total_tokens = usage_total
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], step_no: int, max_steps: int) -> str:
    """步数耗尽后的收尾调用：不带工具，只让它总结已有观察。"""
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据上面已经拿到的信息回答用户；"
            "拿不到的部分明确说拿不到，不要编造一个看起来合理的数字。"
            "不要再请求调用工具。"
        ),
    }]
    try:
        msg, _ = llm.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as e:
        return f"（已达到最大工具调用步数 {max_steps}，收尾回答失败：{type(e).__name__}）"
    return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）"
