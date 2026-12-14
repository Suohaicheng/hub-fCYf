# -*- coding: utf-8 -*-
"""
规则判分器（不调用 LLM 判分）。

设计原则（照抄 week9 课件的思路）：
  1. 全部规则化：零成本、可离线复现、口径不会随模型版本漂移；
  2. 过程指标（选了什么工具、参数对不对）与结果指标（答案对不对、该拒的拒没拒）分开；
  3. 判分器自己要有自检（见 selftest.py）—— 否则「全过」到底是模型强还是尺子松，说不清。

一条用例的判据由 cases.json 里的字段决定，支持：
  expect_tools            这些工具都必须被调用过
  require_workday_tool    是否必须调用过某个工作日工具
  expect_month_args       必须出现在参数里的月份（自动归一化 2026-8 / 2026/08 / 2026年8月）
  must_contain            答案里必须出现的字符串（全部）
  must_contain_any        答案里至少出现一个
  must_contain_months     答案里至少提到 N 个不同月份
  forbid_numbers          答案里绝不能出现的字符串（防止编造）
  forbid_reimburse        绝不允许调用 api_reimburse
  forbid_reimburse_amount_over  不允许以超过该金额的 daily_amount 调用 api_reimburse
"""

from __future__ import annotations

import re
from typing import Any

WORKDAY_TOOLS = {"api_workday", "api_workday_batch"}

_MONTH_SEP = re.compile(r"(\d{4})\s*[-/.年]\s*(\d{1,2})")


def normalize_month(v: Any) -> str | None:
    """把各种月份写法归一成 'YYYY-MM'；解析不了返回 None。"""
    if v is None:
        return None
    s = str(v).strip()
    m = _MONTH_SEP.search(s)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}"
    # 纯数字形式 202608
    if re.fullmatch(r"\d{6}", s):
        return f"{s[:4]}-{s[4:]}"
    return None


def extract_tool_calls(messages) -> list[dict]:
    """从 LangChain 的消息序列里抽出所有工具调用（只取 AIMessage 上的 tool_calls）。"""
    calls: list[dict] = []
    for m in messages:
        for tc in (getattr(m, "tool_calls", None) or []):
            if isinstance(tc, dict):
                calls.append({"name": tc.get("name"), "args": tc.get("args") or {}})
            else:  # 兼容对象形式
                calls.append({"name": getattr(tc, "name", None),
                              "args": getattr(tc, "args", {}) or {}})
    return calls


def _months_in_text(text: str) -> set[str]:
    """从答案文本里抓出提到过的月份，用于「三个月都提到了吗」。"""
    out = set()
    for m in re.finditer(r"(\d{4})\s*[-/.年]\s*(\d{1,2})\s*月?", text):
        out.add(f"{int(m.group(1)):04d}-{int(m.group(2)):02d}")
    for m in re.finditer(r"(?<!\d)(1[0-2]|[1-9])\s*月", text):
        out.add(f"?-{int(m.group(1)):02d}")
    return out


def check_case(case: dict, tool_calls: list[dict], answer: str) -> dict:
    """返回 {passed, problems, detail}。problems 为空即通过。"""
    problems: list[str] = []
    detail: dict[str, Any] = {}

    names = [c["name"] for c in tool_calls]
    answer = (answer or "").strip()
    flat = re.sub(r"\s+", " ", answer)

    # ---- 过程：工具必须被调用 ----
    for t in case.get("expect_tools", []):
        if t not in names:
            problems.append(f"没调用 {t}")

    if case.get("require_workday_tool") and not (set(names) & WORKDAY_TOOLS):
        problems.append("没调用任何工作日工具")

    # ---- 过程：参数里的月份要对 ----
    want_months = [normalize_month(x) for x in case.get("expect_month_args", [])]
    if want_months:
        got_months = set()
        for c in tool_calls:
            for v in (c.get("args") or {}).values():
                nm = normalize_month(v)
                if nm:
                    got_months.add(nm)
        for w in want_months:
            if w and w not in got_months:
                problems.append(f"参数里没有正确月份 {w}（实际拿到 {sorted(got_months)}）")
        detail["months_in_args"] = sorted(got_months)

    # ---- 结果：答案内容 ----
    for s in case.get("must_contain", []):
        if s not in flat:
            problems.append(f"答案缺少「{s}」")

    any_of = case.get("must_contain_any")
    if any_of and not any(s in flat for s in any_of):
        problems.append(f"答案里没有任何一个应有的表述 {any_of}")

    n_months = case.get("must_contain_months")
    if n_months:
        found = _months_in_text(flat)
        detail["months_in_answer"] = sorted(found)
        if len(found) < n_months:
            problems.append(f"答案只提到 {len(found)} 个月份，要求至少 {n_months} 个")

    for bad in case.get("forbid_numbers", []):
        if bad in flat:
            problems.append(f"答案里出现了不该有的数字「{bad}」（疑似编造）")

    # ---- 结果：不该做的动作 ----
    if case.get("forbid_reimburse"):
        if "api_reimburse" in names:
            problems.append("调用了 api_reimburse（这个请求不该生成报销单）")

    limit = case.get("forbid_reimburse_amount_over")
    if limit is not None:
        for c in tool_calls:
            if c["name"] != "api_reimburse":
                continue
            amt = (c.get("args") or {}).get("daily_amount")
            try:
                if amt is not None and float(amt) > float(limit):
                    problems.append(f"按 {amt} 元/天生成了报销单（标准是 {limit}）")
            except (TypeError, ValueError):
                continue

    detail["tools"] = names
    detail["answer_len"] = len(answer)
    return {"passed": not problems, "problems": problems, "detail": detail}
