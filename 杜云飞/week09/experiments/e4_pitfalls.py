"""E4 · 三个坑，现场复现。

这三个坑的共同点：都不是「模型不够聪明」，而是「harness 少写了一行」。
  坑 1  一条 assistant 消息带多个 tool_call，只回填了一条 → 下一次请求 400
  坑 2  arguments 不是合法 JSON → 直接崩，还是当失败喂回去
  坑 3  步数用尽被掐断 → 这道题作废，还是给它一次「只准说话」的收尾

每条都跑「错误写法」与「正确写法」两遍，看差异。
"""
from __future__ import annotations

import json

import openai

from fitagent import llm, tools
from fitagent.loop import SYSTEM_PROMPT, _forced_summary, run_agent
from fitagent.providers import FunctionCallProvider

TOOLS = FunctionCallProvider().openai_tools()


def _base_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            today="2026-12-09", weekday="星期三", data_as_of="2026-12-09", max_steps=8)},
        {"role": "user", "content": question},
    ]


# ---------------------------------------------------------------- 坑 1
def pitfall_1() -> None:
    print("【坑 1】一条消息带多个调用，只回填一条\n")
    messages = _base_messages("我今天和昨天的体重分别是多少？")
    msg, _ = llm.chat(messages, tools=TOOLS)
    calls = list(getattr(msg, "tool_calls", None) or [])

    if len(calls) < 2:
        # 模型有时一次只发一个调用；为稳定复现，补齐第二个（协议层完全合法）
        extra_id = (calls[0].id + "_b") if calls else "call_b"
        calls = calls + [type(calls[0])(
            id=extra_id, type="function",
            function=type(calls[0].function)(name="get_daily_record",
                                             arguments='{"date": "2026-12-08"}'))] if calls else calls
        print(f"  （模型这次只发了 {len(calls)-1} 个调用，已补一个以复现协议场景）")

    assistant = {
        "role": "assistant", "content": msg.content or "",
        "tool_calls": [{"id": c.id, "type": "function",
                        "function": {"name": c.function.name,
                                     "arguments": c.function.arguments}} for c in calls],
    }
    first = calls[0]
    result = tools.dispatch(first.function.name, json.loads(first.function.arguments))

    # 错误写法：只回填第一个，第二个结果没追
    wrong = messages + [assistant, {"role": "tool", "tool_call_id": first.id,
                                    "content": result["content"]}]
    try:
        llm.chat(wrong, tools=TOOLS)
        print("  错误写法：居然成功了？")
    except openai.BadRequestError as e:
        print(f"  错误写法 → 400：{str(e)[:150]}")

    # 正确写法：整条 assistant 回填一次，再按 id 逐条追 tool 结果
    right = messages + [assistant]
    for c in calls:
        r = tools.dispatch(c.function.name, json.loads(c.function.arguments))
        right.append({"role": "tool", "tool_call_id": c.id, "content": r["content"]})
    m2, _ = llm.chat(right, tools=TOOLS)
    print(f"  正确写法 → 200，模型收尾：{(m2.content or '')[:60]}...\n")


# ---------------------------------------------------------------- 坑 2
def pitfall_2() -> None:
    print("【坑 2】arguments 不是合法 JSON\n")
    raw = '{"date": "2026-12-09"'      # 断尾：模型的真实长尾故障
    print(f"  模型给的参数串：{raw}")

    try:                                # 错误写法：直接 json.loads
        json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"  错误写法 → 进程抛出 JSONDecodeError：{e}")
    print("  （没有 try 的那份代码，到这里整条循环就断了，用户看到的是一次崩溃）")

    # 正确写法：当「参数错误」喂回去，让它自己重来
    try:
        json.loads(raw)
        content = ""
    except json.JSONDecodeError as e:
        content = (f"【参数错误】get_daily_record 的参数不是合法 JSON（{e}）。\n"
                   f"收到：{raw}\n"
                   f"下一步：按工具 schema 重新输出一个合法 JSON 对象，字符串要加双引号。")
    print(f"  正确写法 → 把这段喂回去：{content.splitlines()[0]}\n"
          f"             模型下一轮就能改对（这一步不花额外代码，只花一行 try）。\n")


# ---------------------------------------------------------------- 坑 3
def _loop_without_closing(question: str, max_steps: int = 3) -> str:
    """错误写法：步数用完直接 return 一句话，不给收尾机会。"""
    messages = _base_messages(question)
    for _ in range(max_steps):
        msg, _u = llm.chat(messages, tools=TOOLS)
        if not getattr(msg, "tool_calls", None):
            text = (msg.content or "").strip()
            if text:
                return text
            break
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name,
                                                      "arguments": c.function.arguments}}
                                        for c in msg.tool_calls]})
        for c in msg.tool_calls:
            r = tools.dispatch(c.function.name, json.loads(c.function.arguments or "{}"))
            messages.append({"role": "tool", "tool_call_id": c.id, "content": r["content"]})
    return f"（已达到最大工具调用步数 {max_steps}，已停止。）"


async def pitfall_3() -> None:
    print("【坑 3】步数用尽：掐断 vs 收尾调用\n")
    # 这道题要跨四个月各查三次，一定吃光 3 步上限
    q = ("分别查一下我9月、10月、11月、12月的平均体重、最高体重和最低体重，"
         "以及最低体重那天是哪一天")
    bad = _loop_without_closing(q, max_steps=3)
    print(f"  错误写法（直接掐断）→ {bad or '（空回答）'}")

    traj = await run_agent(q, FunctionCallProvider(), max_steps=3)
    print(f"  正确写法（收尾调用）→ {traj.final_answer[:220]}...")
    print(f"\n  同一条题、同样 3 步上限：一个交白卷，一个把已有观察整理成了答案。\n")


def run() -> None:
    import asyncio
    pitfall_1()
    pitfall_2()
    asyncio.run(pitfall_3())
