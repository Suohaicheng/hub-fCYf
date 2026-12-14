"""无需 API Key 的传输自检；另在 MCP 模式实际调用 week07 BERT。"""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_app.modes import run_mode


def scripted_model(messages, tools):
    if any(message["role"] == "tool" for message in messages) or not tools:
        return SimpleNamespace(content="已收到工具结果。", tool_calls=None), {"prompt": 0, "completion": 0}
    name = tools[0]["function"]["name"]
    if name == "run_cli":
        args = {"command": "schema --event-type 股份回购"}
    else:
        name = "get_event_schema"
        args = {"event_type": "股份回购"}
    call = SimpleNamespace(id="call_1", function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)))
    return SimpleNamespace(content="", tool_calls=[call]), {"prompt": 0, "completion": 0}


def scripted_extract(messages, tools):
    if any(message["role"] == "tool" for message in messages) or not tools:
        return SimpleNamespace(content="已收到抽取结果。", tool_calls=None), {"prompt": 0, "completion": 0}
    call = SimpleNamespace(id="call_extract", function=SimpleNamespace(
        name="extract_events",
        arguments=json.dumps({"text": "翔鹭钨业：股东众达投资854.68万股股份解除质押"}, ensure_ascii=False)))
    return SimpleNamespace(content="", tool_calls=[call]), {"prompt": 0, "completion": 0}


async def main():
    for mode in ("function_call", "cli", "mcp"):
        trace = await run_mode("查询股份回购的角色", mode, model_chat=scripted_model)
        assert trace["step_count"] == 1, trace
        assert trace["steps"][0]["ok"], trace
        assert trace["final_answer"], trace
        print(f"{mode}: PASS ({trace['steps'][0]['latency_ms']} ms)")
    trace = await run_mode("分析公告事件", "mcp", model_chat=scripted_extract)
    assert trace["step_count"] == 1, trace
    assert trace["steps"][0]["ok"], trace
    result = json.loads(trace["steps"][0]["observation"])
    assert result["events"], trace
    print(f"mcp + BERT extract: PASS ({trace['steps'][0]['latency_ms']} ms)")


if __name__ == "__main__":
    asyncio.run(main())
