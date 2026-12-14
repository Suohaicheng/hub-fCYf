"""
ReAct 主循环：三种接法（函数调用 / 命令行 / 跨进程）共用这一份实现。

分工很清楚：
  循环负责「问模型 -> 解析动作 -> 执行 -> 回填观察 -> 再问」；
  Provider 负责「工具怎么暴露给模型」和「一次调用怎么执行」。
所以换接入方式不需要动循环，换 Provider 就行。

四个必须处理对的细节（都是会直接炸的地方）：
  1. 一条 assistant 消息可以带多个 tool_calls。必须先把整条消息回填一次，
     再逐条追加 tool 结果；顺序错了，下一次请求 400。
  2. 参数不一定是合法 JSON。当失败处理并把原因喂回去，不动进程。
  3. 步数用尽要给模型一次「只说话、不准调工具」的收尾机会，
     否则它把步数全花在查数据上，最后输出「已达到最大步数」，这题作废。
  4. 步数在带多个调用的那一批里也可能用完——用完的那几个不能再执行，
     但必须给每个 tool_call_id 回一条「未执行」的消息，否则下一次请求不合法。
"""

import json
import time
from datetime import datetime
from typing import Callable, Optional, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory

SYSTEM_PROMPT = """你是一名能调用工具的助手。

今天是 {today}（{weekday}），默认时区 Asia/Shanghai。
用户说「今天」「明天」「下周」「最近几天」这类相对时间时，
先按上面的日期换算成具体日期；你无法从训练数据里知道今天是几号。

工作原则：
1. 涉及具体事实（时间、天气、汇率、算数结果、待办清单）时必须调用工具，不要凭记忆回答。
2. 工具返回失败时，如实告诉用户「查不到」以及原因，不要编造一个看起来合理的结果。
3. 一步只做一件事；需要多个信息就分步调用，后一步的参数可以用前一步的返回值。
4. 同一个调用连续失败两次就停下来，换参数或换工具，不要原样重试。
5. 回答里说明数据来源与时间点（天气和汇率都会变）。
6. 不做医疗、法律、投资建议；用户问到时直接说明这超出你的能力边界。

当前最多允许 {max_steps} 步工具调用，请用最少步骤解决。

可用工具：{tool_names}"""


class ToolProvider(Protocol):
    """工具接入方的契约。三种接法各自实现，循环只认这两个方法。"""

    name: str

    def openai_tools(self) -> list[dict]:
        """返回给模型的工具清单（OpenAI tools 格式）。"""
        ...

    async def call(self, tool_name: str, args: dict) -> dict:
        """执行一次工具调用，返回 {ok, content, error_type, latency_ms}。"""
        ...


Emit = Callable[[dict], object]


def _noop(_event: dict) -> None:
    pass


class NoToolProvider:
    """
    不给任何工具的对照实现（「纯靠模型自己」的基线）。

    它的价值不是演示，而是给曲线一个起点：
    同一个模型、同一批问题，不接工具能拿多少分。没有这个数，
    「接上工具后涨了多少」就无从谈起。
    """

    name = "no_tools"

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {
            "ok": False,
            "content": "当前没有可用工具。",
            "error_type": "exec_error",
            "latency_ms": 0,
        }


def _merge_usage(total: dict, part: dict) -> dict:
    return {
        "prompt": total.get("prompt", 0) + part.get("prompt", 0),
        "completion": total.get("completion", 0) + part.get("completion", 0),
        "total": total.get("total", 0) + part.get("total", 0),
    }


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Optional[Emit] = None,
) -> Trajectory:
    """
    跑一次完整的 Agent 问答。

    emit 是给界面/日志的回调：每完成一步就推一次事件，
    而不是等整条轨迹跑完再一次性返回。现场演示时，
    「看着它一步步想」和「最后蹦出一个 JSON」是完全不同的观感。
    """
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    now = datetime.now()
    weekdays = "一二三四五六日"
    tools = provider.openai_tools()
    tool_names = ", ".join(
        t.get("function", {}).get("name", "") for t in tools
    ) or "（无）"

    try:
        traj.model = llm_client.config()["model"]
    except llm_client.LLMConfigError:
        traj.model = ""

    messages: list[dict] = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.format(
                max_steps=max_steps,
                today=now.strftime("%Y-%m-%d"),
                weekday="星期" + weekdays[now.weekday()],
                tool_names=tool_names,
            ),
        },
        {"role": "user", "content": question},
    ]

    emit(
        {
            "type": "start",
            "mode": provider.name,
            "question": question,
            "model": traj.model,
            "tools": [t.get("function", {}).get("name") for t in tools],
        }
    )

    usage_total: dict = {"prompt": 0, "completion": 0, "total": 0}
    step_no = 0

    while step_no < max_steps:
        reply = llm_client.chat(messages, tools=tools)
        usage_total = _merge_usage(usage_total, reply.usage)

        if not reply.tool_calls:
            # 没有工具调用 = 模型认为可以收尾了
            traj.final_answer = (reply.content or "").strip()
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage_total
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 整条 assistant 消息先回填一次（含全部 tool_calls），再逐条追加 tool 结果
        messages.append(
            {
                "role": "assistant",
                "content": reply.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }
                    for tc in reply.tool_calls
                ],
            }
        )

        for tc in reply.tool_calls:
            name = tc.name
            raw_args = tc.arguments or "{}"

            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    raise ValueError("参数必须是 JSON 对象")
                parse_error = ""
            except (json.JSONDecodeError, ValueError) as e:
                args = {}
                parse_error = (
                    f"【参数错误】{name} 的参数不是合法 JSON（{e}）。"
                    f"收到的是：{raw_args[:200]}。下一步：重新生成一个合法 JSON 对象，不要原样重发。"
                )

            # 步数在批内用尽：不再执行，但仍要回答这个 tool_call_id
            if not parse_error and step_no >= max_steps:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": (
                            "【未执行】本次工具调用超出步数上限，没有执行。"
                            "请仅根据已经拿到的信息作答；拿不到的部分明确说明。"
                        ),
                    }
                )
                traj.skipped_calls += 1
                continue

            step_no += 1
            emit({"type": "tool_start", "step": step_no, "tool": name, "args": args,
                  "raw_args": raw_args})

            if parse_error:
                res = {
                    "ok": False,
                    "content": parse_error,
                    "error_type": "exec_error",
                    "latency_ms": 0,
                }
            else:
                res = await provider.call(name, args)

            step = Step(
                step=step_no,
                thought=(reply.content or "").strip(),
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=reply.usage,
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})

            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": res.get("content", "")}
            )

    # 步数用尽：再给一次「只准说话、不准调工具」的机会，
    # 把已经查到的整理成答案，而不是直接掐断。
    answer, summary_usage = _forced_summary(messages, step_no, max_steps)
    traj.final_answer = answer
    usage_total = _merge_usage(usage_total, summary_usage)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.total_tokens = usage_total
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], step_no: int, max_steps: int):
    """步数耗尽后的收尾调用：不带工具，只让它总结已有的观察。返回 (文本, 用量)。"""
    closing = messages + [
        {
            "role": "user",
            "content": (
                f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
                "请仅根据上面已经拿到的信息回答用户；拿不到的部分明确说拿不到，不要编造。"
                "不要再请求调用工具。"
            ),
        }
    ]
    try:
        reply = llm_client.chat(closing, tools=None)
    except Exception as e:
        return f"（已达到最大工具调用步数 {max_steps}，收尾回答失败：{type(e).__name__}）", {}

    text = (reply.content or "").strip()
    if text:
        return text, reply.usage
    return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）", reply.usage
