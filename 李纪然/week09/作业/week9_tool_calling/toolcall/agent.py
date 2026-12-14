"""ReAct / Function Calling 主循环。

协议本身很简单，难的是那些“不写就会在课堂上翻车”的细节：

1. 一条 assistant 消息可能带多个 tool_calls，必须先整体回填 assistant 消息，
   再按顺序逐条追加 tool 消息。顺序错了，下一次请求直接 400。
2. 参数 JSON 可能不合法。这不是异常，是模型的一种真实输出，要变成
   一条可读的 tool 消息回填给它，让它自己改。
3. 步数用尽时不能再调工具，但也不能直接掐断——要再给模型一次
   “只总结、不动手”的机会，否则前面查到的信息全浪费。
4. 工具失败不能打断循环；失败信息本身就是给模型的提示词。
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Callable

from .llm import LLMError
from .prompt import FORCED_SUMMARY, build_assistant_message, build_system_prompt, build_tool_message
from .tools import REGISTRY, ToolRegistry
from .types import Step, ToolCall, ToolResult, Trajectory

Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


class Agent:
    def __init__(
        self,
        model,
        registry: ToolRegistry | None = None,
        *,
        max_steps: int = 6,
        emit: Emit | None = None,
        now: datetime | None = None,
    ):
        self.model = model
        self.registry = registry or REGISTRY
        self.max_steps = max_steps
        self.emit = emit or _noop
        self.now = now

    def run(self, question: str) -> Trajectory:
        question = (question or "").strip()
        trace = Trajectory(question=question, backend=self.model.backend, model=self.model.name)
        started = time.perf_counter()

        messages: list[dict] = [
            {"role": "system", "content": build_system_prompt(self.registry, self.max_steps, self.now)},
            {"role": "user", "content": question},
        ]
        tools = self.registry.openai_schema()
        self.emit({
            "type": "start",
            "backend": trace.backend,
            "model": trace.model,
            "question": question,
            "tools": self.registry.names(),
        })

        used = 0
        try:
            while used < self.max_steps:
                reply = self.model.chat(messages, tools=tools)
                if not reply.tool_calls:
                    trace.final_answer = (reply.content or "").strip() or "（模型没有返回内容）"
                    trace.stopped_reason = "final"
                    _add_usage(trace, reply.usage)
                    break

                messages.append(build_assistant_message(
                    reply.content,
                    [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": call.arguments},
                        }
                        for call in reply.tool_calls
                    ],
                ))

                for index, call in enumerate(reply.tool_calls):
                    if used >= self.max_steps:
                        # 协议要求每个 tool_call 都有对应的 tool 消息；跳过执行也要回一条，
                        # 否则收尾请求的消息序列不完整。
                        messages.append(build_tool_message(
                            call.id,
                            "工具调用失败：已达到最大工具调用步数，本次调用未执行。",
                        ))
                        continue

                    result, args = self._execute(call)
                    used += 1
                    step = Step(
                        index=used,
                        thought=(reply.content or "").strip(),
                        tool=call.name,
                        args=args,
                        observation=result.content,
                        ok=result.ok,
                        error_type=result.error_type,
                        latency_ms=result.latency_ms,
                        # 一次 assistant 回复的 token 记在它触发的第一个工具步骤上，避免重复计数
                        usage=reply.usage if index == 0 else {},
                    )
                    trace.add(step)
                    messages.append(build_tool_message(call.id, result.content))
                    self.emit({"type": "step", "step": step.to_dict()})
            else:
                trace.stopped_reason = "max_steps"

            if trace.stopped_reason == "max_steps":
                trace.final_answer = self._forced_summary(messages, trace)
        except LLMError as exc:
            trace.stopped_reason = "llm_error"
            trace.final_answer = f"模型调用失败：{exc}"
            self.emit({"type": "error", "message": str(exc)})
        except Exception as exc:  # 兜底：循环本身出错也要留下轨迹，而不是抛给用户
            trace.stopped_reason = "internal_error"
            trace.final_answer = f"Agent 内部错误（{type(exc).__name__}: {exc}）。请把这条轨迹反馈给开发者。"
            self.emit({"type": "error", "message": str(exc)})

        trace.duration_ms = int((time.perf_counter() - started) * 1000)
        self.emit({"type": "final", "trajectory": trace.to_dict()})
        return trace

    # ------------------------------------------------------------------ 内部
    def _execute(self, call: ToolCall) -> tuple[ToolResult, dict]:
        """解析参数并执行；参数解析失败也返回结构化的 ToolResult。"""
        raw = call.arguments or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError as exc:
            return (
                ToolResult(
                    ok=False,
                    error_type="bad_arguments",
                    content=(
                        f"工具调用失败：参数不是合法 JSON（{exc}）。"
                        f"你发来的是：{raw[:200]}。请重新生成完整的 JSON 对象，"
                        "字符串要用双引号，数字不要加引号。"
                    ),
                ),
                {},
            )
        if not isinstance(args, dict):
            return (
                ToolResult(
                    ok=False,
                    error_type="bad_arguments",
                    content=f"工具调用失败：参数必须是 JSON 对象，收到 {type(args).__name__}。",
                ),
                {},
            )
        return self.registry.call(call.name, args), args

    def _forced_summary(self, messages: list[dict], trace: Trajectory) -> str:
        closing = messages + [{"role": "user", "content": FORCED_SUMMARY}]
        try:
            reply = self.model.chat(closing, tools=None)
            _add_usage(trace, reply.usage)
            text = (reply.content or "").strip()
            if text:
                return text
        except LLMError as exc:
            return f"（已达到最大工具调用步数 {self.max_steps}，且收尾回答失败：{exc}）"
        return f"（已达到最大工具调用步数 {self.max_steps}，且未能生成收尾回答。）"


def _add_usage(trace: Trajectory, usage: dict) -> None:
    for key in ("prompt", "completion", "total"):
        trace.usage[key] = trace.usage.get(key, 0) + int((usage or {}).get(key, 0) or 0)
