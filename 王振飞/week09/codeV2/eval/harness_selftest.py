"""不依赖真实模型或 BERT 的循环边界自检。"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_app.harness import run_agent


class FakeProvider:
    name = "fake"

    def __init__(self):
        self.called = []

    def openai_tools(self):
        return [{"function": {"name": "schema"}}]

    async def call(self, name, args):
        self.called.append((name, args))
        return {"ok": True, "content": "已查询"}


def scripted_model(messages, tools):
    if not tools:
        replies = [message for message in messages if message["role"] == "tool"]
        assert len(replies) == 2  # 两个 tool_call_id 都得到回应
        return SimpleNamespace(content="按已有结果回答", tool_calls=[]), {}
    calls = [SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(
        name="schema", arguments="{}")) for i in range(2)]
    return SimpleNamespace(content="", tool_calls=calls), {}


def two_step_model(messages, tools):
    tool_count = sum(message["role"] == "tool" for message in messages)
    if tool_count == 2:
        return SimpleNamespace(content="最终回答", tool_calls=[]), {"prompt": 30, "completion": 5}
    name = "extract_events" if tool_count == 0 else "get_event_schema"
    call = SimpleNamespace(id=f"call_{tool_count}", function=SimpleNamespace(name=name, arguments="{}"))
    return SimpleNamespace(content="", tool_calls=[call]), {"prompt": 10, "completion": 2}


async def main():
    provider = FakeProvider()
    events = []
    trace = await run_agent("查询事件类型", provider, max_steps=1,
                            emit=events.append, model_chat=scripted_model)
    assert trace["step_count"] == 1, trace
    assert len(provider.called) == 1, provider.called
    assert trace["final_answer"] == "按已有结果回答", trace
    assert [event["type"] for event in events].count("step") == 1, events
    assert len(trace["model_calls"]) == 2, trace
    assert trace["model_calls"][1]["phase"] == "final_after_limit", trace

    trace = await run_agent("分析公告", FakeProvider(), model_chat=two_step_model)
    calls = trace["model_calls"]
    assert len(calls) == 3 and trace["step_count"] == 2, trace
    assert [len(call["request"]["messages"]) for call in calls] == [2, 4, 6], calls
    assert calls[0]["request"]["messages"][-1] == {"role": "user", "content": "分析公告"}, calls
    assert calls[1]["request"]["messages"][-1]["content"] == "已查询", calls
    assert calls[2]["response"]["content"] == "最终回答", calls
    assert trace["total_tokens"] == {"prompt": 50, "completion": 9}, trace
    print("Harness step limit and tool replies: PASS")
    print("Model request and response snapshots: PASS")


if __name__ == "__main__":
    asyncio.run(main())
