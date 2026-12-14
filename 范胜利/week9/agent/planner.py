# -*- coding: utf-8 -*-
"""规划器：默认规则策略，可选 OpenAI 兼容的大模型规划器。"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Optional

from .core import AgentState, Decision, compose_answer
from .tools.calculator import extract_expressions


class RulePlanner:
    """离线、可复现的策略：按“缺什么补什么”的顺序编排工具。"""

    name = "rules"

    def next(self, state: AgentState) -> Decision:
        query = state.query
        intent = analyse(query)

        # 寒暄/能力询问不必调用模型，直接给出确定性说明。
        if intent["smalltalk"]:
            return Decision(
                kind="final", source=self.name,
                thought="这是寒暄或能力询问，直接说明 Agent 的能力边界",
                answer=_capabilities(),
            )

        if intent["math"] and not state.has_run("calculator"):
            arguments = {"expression": intent["math"]}
            if intent.get("math_extra"):
                arguments["extra_expressions"] = intent["math_extra"]
            return Decision(
                kind="tool", source=self.name,
                thought=f"识别到数学计算，先交给精确计算器：{intent['math']}",
                tool="calculator",
                arguments=arguments,
            )

        if intent["stats_text"] and not state.has_run("text_stats"):
            return Decision(
                kind="tool", source=self.name,
                thought="识别到字数/文本统计需求",
                tool="text_stats",
                arguments={"text": intent["stats_text"]},
            )

        if intent["search"] and not state.has_run("knowledge_search"):
            return Decision(
                kind="tool", source=self.name,
                thought="这是需要依据的知识型问题，先检索本地知识库",
                tool="knowledge_search",
                arguments={"query": query, "top_k": 3},
            )

        if intent["lm"] and not state.has_run("local_lm"):
            instruction = _lm_instruction(state, intent)
            return Decision(
                kind="tool", source=self.name,
                thought="需要语言生成，调用第 5 周训练好的 SFT 小模型",
                tool="local_lm",
                arguments={
                    "instruction": instruction,
                    "max_new": 96,
                    "temperature": 0.0,
                    "top_k": 0,
                    "rep_penalty": 1.3,
                },
            )

        return Decision(
            kind="final", source=self.name,
            thought="已有观察足够，整理最终回答",
            answer=compose_answer(state),
        )


class RemotePlanner:
    """OpenAI 兼容 Chat Completions 规划器；失败时自动回退到规则规划器。"""

    def __init__(self, base_url: str, api_key: str, model: str,
                 fallback: RulePlanner, timeout: float = 20.0):
        self.base_url = _completions_url(base_url)
        self.api_key = api_key
        self.model = model
        self.fallback = fallback
        self.timeout = timeout
        self.last_error: Optional[str] = None
        self.name = "remote-llm"
        self.tool_specs: list = []

    def next(self, state: AgentState) -> Decision:
        try:
            decision = self._ask(state)
            self.last_error = None
            return decision
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            decision = self.fallback.next(state)
            decision.source = "rules(fallback)"
            decision.thought = (
                f"远程规划不可用（{self.last_error}），回退到规则规划。"
                + decision.thought
            )
            return decision

    def _ask(self, state: AgentState) -> Decision:
        tools = self.tool_specs
        system = (
            "你是一个工具型 Agent 的规划器。根据用户问题和已有观察，决定下一步。"
            "只能输出一个 JSON 对象，不要输出 markdown 代码块或额外文字。"
            "格式一（调用工具）："
            '{"thought":"...","action":"工具名","arguments":{...}}；'
            "格式二（可以回答）："
            '{"thought":"...","action":"final","answer":"..."}。'
            "不要重复调用已经执行过的工具。若已有足够信息，优先 final。"
            "final 的 answer 要直接、可读，保留工具给出的精确数字与引用。"
        )
        user = json.dumps({
            "question": state.query,
            "tools": tools,
            "steps": state.history(limit=700),
            "remaining_steps": 6 - len(state.steps),
        }, ensure_ascii=False)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
            "max_tokens": 600,
        }
        request = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        data = _parse_json(content)
        action = str(data.get("action", "")).strip()
        thought = str(data.get("thought", "")).strip()
        if action == "final":
            answer = str(data.get("answer", "")).strip()
            if not answer:
                raise ValueError("final 缺少 answer")
            return Decision(kind="final", source=self.name, thought=thought, answer=answer)
        arguments = data.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise ValueError("arguments 必须是对象")
        return Decision(
            kind="tool", source=self.name, thought=thought,
            tool=action, arguments=arguments,
        )


class AutoPlanner:
    """远程优先、规则兜底；对外仍是一个 Planner。"""

    def __init__(self, primary: RemotePlanner, fallback: RulePlanner):
        self.primary = primary
        self.fallback = fallback
        self.name = "auto(remote→rules)"

    def next(self, state: AgentState) -> Decision:
        return self.primary.next(state)


def build_planner(mode: str = "auto") -> object:
    rules = RulePlanner()
    mode = (mode or "auto").lower()
    if mode == "rules":
        return rules
    if mode in ("auto", "remote"):
        base = os.environ.get("AGENT_LLM_BASE_URL", "").strip()
        key = (os.environ.get("AGENT_LLM_API_KEY")
               or os.environ.get("OPENAI_API_KEY") or "").strip()
        model = os.environ.get("AGENT_LLM_MODEL", "gpt-4o-mini").strip()
        if base and (key or _is_local(base)):
            remote = RemotePlanner(base, key, model, rules)
            return remote if mode == "remote" else AutoPlanner(remote, rules)
        if mode == "remote":
            raise RuntimeError(
                "planner=remote 需要设置 AGENT_LLM_BASE_URL 和 AGENT_LLM_API_KEY"
            )
    return rules


def analyse(query: str) -> dict:
    """轻量意图分析；只服务于规则规划，不追求覆盖所有自然语言。"""
    text = (query or "").strip()
    math_exprs = extract_expressions(text)
    math_expr = math_exprs[0] if math_exprs else None
    math_extra = math_exprs[1:]
    stats_text = _extract_stats_text(text)
    explain = any(k in text for k in ("解释", "说明", "步骤", "为什么", "讲讲", "展开"))
    smalltalk = bool(re.match(
        r"^(你好|您好|hi|hello|在吗|嗨|谢谢|感谢|你是谁|你叫什么|你能做什么|你会什么|介绍一下你)",
        text, re.I,
    ))

    search = bool(re.search(
        r"介绍|是什么|什么是|谁是|哪里|位于|历史|背景|原理|概念|区别|"
        r"为什么|怎么|如何|资料|知识|项目|模型|agent|NLP|杭州|奥运|课程|作业",
        text, re.I,
    ))
    # 纯计算/统计不应被知识检索打断；用户明确要“资料/解释”时例外。
    math_only = bool(math_expr) and not explain and not stats_text
    stats_only = bool(stats_text) and not explain
    if (math_only or stats_only) and not re.search(r"资料|知识|原理", text):
        search = False

    lm = not (math_only or stats_only)
    return {
        "math": math_expr,
        "math_extra": math_extra,
        "stats_text": stats_text,
        "search": search,
        "lm": lm,
        "explain": explain,
        "smalltalk": smalltalk,
    }


def _lm_instruction(state: AgentState, intent: dict) -> str:
    query = state.query
    calc = state.last("calculator")
    if intent["math"] and calc and calc.ok:
        value = calc.data.get("formatted", "")
        return f"请用一句自然语言说明这个计算结果的含义：{intent['math']} 的结果是 {value}。"
    if intent["stats_text"] and intent["explain"]:
        return f"请用一句自然语言解读这个统计结果：{query}"
    return query


def _extract_stats_text(query: str) -> Optional[str]:
    quoted = re.findall(r"[“\"「『](.+?)[”\"」』]", query)
    if quoted:
        return max(quoted, key=len)
    if "：" in query or ":" in query:
        payload = re.split(r"[：:]", query, maxsplit=1)[1].strip()
        if payload and any(k in query for k in ("统计", "字数", "字符", "多少字", "长度")):
            return payload
    # “统计/字数”后面没有冒号时，尝试取“统计”之后的全部内容，但排除元指令。
    match = re.search(r"(?:统计|计算)(?:一下)?(?:这段|下面这段)?(?:话|文字|文本|句子)?"
                      r"(?:的)?(?:字数|字符数|长度)(?:是|为|：|:)?\s*(.+)", query)
    if match:
        payload = match.group(1).strip(" ：:，,")
        if len(payload) >= 2:
            return payload
    return None


def _capabilities() -> str:
    return (
        "我是 **week9 工具型 Agent**。我可以：\n\n"
        "- 用 `calculator` 精确计算（支持平均数、标准差、折扣、百分比等）；\n"
        "- 用 `text_stats` 统计字数、句子和高频字符；\n"
        "- 用 `knowledge_search` 检索项目内置知识库并给出来源；\n"
        "- 用 `local_lm` 调用第 5 周训练好的 284 万参数 SFT 小模型做开放问答。\n\n"
        "试试：“计算 23、45、67、89、12 的平均数和标准差”或“介绍一下杭州”。"
    )


def _completions_url(base: str) -> str:
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _is_local(url: str) -> bool:
    return any(host in url for host in ("127.0.0.1", "localhost", "0.0.0.0"))


def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("模型没有返回 JSON")
    return json.loads(text[start:end + 1])
