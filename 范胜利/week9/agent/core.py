# -*- coding: utf-8 -*-
"""Agent 主循环、状态、轨迹与最终回答编排。"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .tools.base import ToolRegistry, ToolResult


@dataclass
class Decision:
    """规划器的一步决策：调用工具，或直接给出最终回答。"""
    kind: str  # "tool" | "final"
    thought: str = ""
    tool: Optional[str] = None
    arguments: Dict[str, Any] = field(default_factory=dict)
    answer: Optional[str] = None
    source: str = "rules"


@dataclass
class Step:
    index: int
    thought: str
    action: str
    arguments: Dict[str, Any]
    observation: str
    ok: bool
    latency_ms: float = 0.0
    source: str = "rules"
    error: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = asdict(self)
        if len(payload["observation"]) > 1200:
            payload["observation"] = payload["observation"][:1200] + "…"
        return payload


@dataclass
class AgentResult:
    query: str
    answer: str
    steps: List[Step]
    elapsed_ms: float
    planner: str
    warnings: List[str] = field(default_factory=list)

    @property
    def tools_used(self) -> List[str]:
        return [step.action for step in self.steps if step.ok]

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "answer": self.answer,
            "steps": [step.to_dict() for step in self.steps],
            "elapsed_ms": self.elapsed_ms,
            "planner": self.planner,
            "tools_used": self.tools_used,
            "warnings": self.warnings,
        }


class AgentState:
    """一次运行的短期记忆：原始问题、每一步观察、已尝试的工具。"""

    def __init__(self, query: str):
        self.query = query
        self.steps: List[Step] = []
        self.observations: Dict[str, ToolResult] = {}
        self.attempted: set[str] = set()

    def has_run(self, tool: str) -> bool:
        return tool in self.attempted

    def last(self, tool: str) -> Optional[ToolResult]:
        return self.observations.get(tool)

    def add(self, step: Step, result: ToolResult) -> None:
        self.steps.append(step)
        self.attempted.add(step.action)
        self.observations[step.action] = result

    def history(self, limit: int = 1000) -> List[dict]:
        history = []
        for step in self.steps:
            observation = step.observation
            if len(observation) > limit:
                observation = observation[:limit] + "…"
            history.append({
                "thought": step.thought,
                "action": step.action,
                "arguments": step.arguments,
                "observation": observation,
                "ok": step.ok,
                "error": step.error,
            })
        return history


class Agent:
    """规划 → 调用工具 → 观察 → 再规划的同步 Agent。"""

    def __init__(self, tools: ToolRegistry, planner, max_steps: int = 6,
                 name: str = "week9-tool-agent"):
        self.tools = tools
        self.planner = planner
        self.max_steps = max(1, int(max_steps))
        self.name = name

    def run(self, query: str) -> AgentResult:
        query = (query or "").strip()
        if not query:
            raise ValueError("问题不能为空")

        state = AgentState(query)
        warnings: List[str] = []
        t0 = time.perf_counter()

        for index in range(1, self.max_steps + 1):
            try:
                decision = self.planner.next(state)
            except Exception as exc:
                warnings.append(f"规划器异常，已回退：{type(exc).__name__}: {exc}")
                decision = Decision(
                    kind="final", source=getattr(self.planner, "name", "unknown"),
                    answer=compose_answer(state),
                    thought="规划器异常，使用已有观察直接收尾",
                )

            if decision.kind == "final":
                answer = (decision.answer or "").strip() or compose_answer(state)
                return AgentResult(
                    query=query, answer=answer, steps=state.steps,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
                    planner=getattr(self.planner, "name", "unknown"),
                    warnings=warnings,
                )

            if decision.kind != "tool" or not decision.tool:
                warnings.append("规划器返回了无效动作，已收尾")
                break

            if state.has_run(decision.tool):
                warnings.append(f"工具 {decision.tool} 已执行过，避免重复调用")
                break

            result = self.tools.execute(decision.tool, decision.arguments or {})
            if not result.ok and result.error:
                warnings.append(f"{decision.tool}: {result.error}")

            step = Step(
                index=index,
                thought=decision.thought or f"调用 {decision.tool}",
                action=decision.tool,
                arguments=decision.arguments or {},
                observation=result.content,
                ok=result.ok,
                latency_ms=result.latency_ms,
                source=decision.source,
                error=result.error,
                data=result.data,
            )
            state.add(step, result)

        # 达到步数上限或动作无效：用已有观察强制收尾。
        answer = compose_answer(state)
        if not answer:
            answer = "抱歉，这个问题超出了当前工具与模型的能力范围。"
            warnings.append("没有任何可用观察，返回兜底回答")
        return AgentResult(
            query=query, answer=answer, steps=state.steps,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            planner=getattr(self.planner, "name", "unknown"),
            warnings=warnings,
        )


def compose_answer(state: AgentState) -> str:
    """把工具观察拼成可读答案；不掩盖来源，也不让模型改写精确数字。"""
    sections: List[str] = []
    calc = state.last("calculator")
    stats = state.last("text_stats")
    search = state.last("knowledge_search")
    lm = state.last("local_lm")

    if calc and calc.ok:
        items = calc.data.get("items") or []
        if len(items) > 1:
            lines = ["**计算结果**"]
            for item in items:
                lines.append(f"- `{item['expression']}` = **{item['formatted']}**")
            sections.append("\n".join(lines))
        else:
            value = calc.data.get("formatted", "")
            expression = calc.data.get("expression", "")
            sections.append(f"**计算结果：{value}**\n\n`{expression}`")

    if stats and stats.ok:
        sections.append(f"**文本统计**\n\n{stats.content}")

    if search and search.ok:
        hits = search.data.get("hits") or []
        if hits:
            lines = ["**知识库依据**"]
            for hit in hits:
                lines.append(f"- [{hit['ref']}]《{hit['title']}》：{hit['snippet']}")
            sections.append("\n".join(lines))
        elif search.data.get("matched") is False:
            sections.append("**知识库依据**\n\n没有检索到直接相关的资料。")

    lm_shown = False
    if lm and lm.ok:
        answer = (lm.data.get("answer") or lm.content).strip()
        supported, reason = _model_output_supported(answer, calc, stats, search)
        if not supported:
            sections.append(
                "**模型输出校验**\n\n"
                f"`local_lm` 的回答与工具结果/知识库资料不一致（{reason}），"
                "已自动隐藏，避免把幻觉写进最终答案。"
            )
        else:
            if calc and calc.ok:
                label = "**模型的补充说明**"
            elif search and search.ok and (search.data.get("hits") or []):
                label = "**模型补充（已做关键词核对）**"
            elif stats and stats.ok:
                label = "**模型的补充说明**"
            else:
                label = "**小模型回答（无外部依据，可能不准确）**"
            sections.append(f"{label}\n\n{answer}")
            lm_shown = True
    elif lm and not lm.ok:
        sections.append("**模型回答**\n\n往期小模型这次没有生成有效内容。")

    if not sections:
        if state.steps:
            return "工具执行完成，但没有得到可用结果。"
        return ""

    body = "\n\n".join(sections)
    if lm_shown:
        body += "\n\n> 模型部分由第 5 周训练的 284 万参数字符级 SFT 小模型生成，事实与推理能力有限。"
    return body


_STOP_TERMS = {
    "一个", "一种", "这个", "那个", "我们", "他们", "可以", "以及", "因为",
    "所以", "但是", "如果", "就是", "不是", "已经", "进行", "通过", "其中",
    "相关", "内容", "问题", "回答", "介绍", "什么", "怎么", "如何", "以及",
}


def _terms(text: str) -> set[str]:
    text = (text or "").lower()
    terms: set[str] = set()
    for chunk in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
        if chunk[0].isascii():
            if len(chunk) >= 2:
                terms.add(chunk)
        else:
            for i in range(len(chunk) - 1):
                term = chunk[i:i + 2]
                if term not in _STOP_TERMS:
                    terms.add(term)
    return terms


def _model_output_supported(answer: str, calc, stats, search) -> tuple[bool, str]:
    """用工具结果做一次轻量事实核对；宁可隐藏，也不让幻觉污染最终答案。"""
    answer = (answer or "").strip()
    if not answer:
        return False, "回答为空"

    if calc and calc.ok:
        items = calc.data.get("items") or []
        values = [str(item.get("formatted", "")).replace(",", "") for item in items]
        values = [value for value in values if value]
        if values and not any(value in answer for value in values):
            return False, "没有包含计算器给出的结果"
        return True, ""

    if search and search.ok and (search.data.get("hits") or []):
        hits = search.data["hits"]
        titles = " ".join(hit.get("title", "") for hit in hits)
        snippets = " ".join(hit.get("snippet", "") for hit in hits)
        title_terms = _terms(titles)
        body_terms = _terms(snippets)
        title_hits = sum(1 for term in title_terms if term in answer)
        body_hits = sum(1 for term in body_terms if term in answer)
        if not ((title_hits >= 1 and body_hits >= 2) or body_hits >= 3):
            return False, "与检索资料没有足够的可核对交集"
        return True, ""

    if stats and stats.ok:
        numbers = re.findall(r"\d+", str(stats.data))
        if numbers and not any(number in answer for number in numbers) and "字" not in answer:
            return False, "没有引用统计数字"
        return True, ""

    return True, ""
