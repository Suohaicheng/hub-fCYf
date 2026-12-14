"""CLI 子进程输出必须保持中文原文，避免错误字节进入模型上下文。"""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_app.modes import CliProvider, run_mode


def scripted_model(messages, tools):
    if any(message["role"] == "tool" for message in messages):
        observation = next(message["content"] for message in messages if message["role"] == "tool")
        assert "解除质押" in observation and "\ufffd" not in observation, observation
        return SimpleNamespace(content="已识别解除质押事件。", tool_calls=None), {}
    args = {"command": 'extract --text "翔鹭钨业：股东众达投资854.68万股股份解除质押"'}
    call = SimpleNamespace(id="call_extract", function=SimpleNamespace(
        name="run_cli", arguments=json.dumps(args, ensure_ascii=False)))
    return SimpleNamespace(content="", tool_calls=[call]), {}


async def main():
    provider = CliProvider()
    schema = await provider.call("run_cli", {"command": "schema --event-type 股份回购"})
    assert schema["ok"], schema
    assert "股份回购" in schema["content"] and "\ufffd" not in schema["content"], schema
    print("CLI schema UTF-8: PASS")

    text = "翔鹭钨业：股东众达投资854.68万股股份解除质押"
    result = await provider.call("run_cli", {"command": f'extract --text "{text}"'})
    assert result["ok"], result
    assert "解除质押" in result["content"] and "\ufffd" not in result["content"], result
    data = json.loads(result["content"])
    assert data["events"] and data["events"][0]["type"] == "解除质押", data
    print("CLI BERT extract UTF-8: PASS")

    trace = await run_mode("分析这条公告", "cli", model_chat=scripted_model)
    assert trace["steps"][0]["ok"] and "解除质押" in trace["steps"][0]["observation"], trace
    assert "\ufffd" not in json.dumps(trace, ensure_ascii=False), trace
    print("CLI agent trajectory UTF-8: PASS")


if __name__ == "__main__":
    asyncio.run(main())
