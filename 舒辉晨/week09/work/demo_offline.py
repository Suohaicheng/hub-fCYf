"""
离线演示：用脚本化的「替身模型」跑完整循环，不需要 API Key、不花 token。

它是什么、不是什么：
  这是**验证链路**用的，不是语言模型。它按预设脚本吐出 tool_calls，
  用来演示循环本身的行为：单调用、一条消息多调用、失败后恢复、步数用尽。
  真实的问答请配置 LLM_API_KEY 后跑 main.py —— 两者的工具、循环、轨迹完全一样，
  唯一的差别是谁在决定下一步。

跑法：
  "D:/sdk/miniconda3/envs/py312/python.exe" demo_offline.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from common import llm_client  # noqa: E402
from common.llm_client import Reply, ToolCall  # noqa: E402
from harness.react import run_agent  # noqa: E402
from main import make_printer  # noqa: E402
from modes.function_call.runner import FunctionCallProvider  # noqa: E402


class ScriptedModel:
    """按顺序吐预设 Reply。usage 全为 0：没有真模型，就没有真 token。"""

    name = "scripted"

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = 0

    def __call__(self, messages, tools=None, **kwargs):
        self.calls += 1
        if not self._replies:
            raise AssertionError("脚本已用完，但循环还在请求——说明收尾逻辑有问题")
        return self._replies.pop(0)


def reply(content="", calls=None):
    tool_calls = []
    for i, (name, args) in enumerate(calls or []):
        tool_calls.append(
            ToolCall(
                id=f"call_{name}_{i}",
                name=name,
                arguments=__import__("json").dumps(args, ensure_ascii=False),
            )
        )
    return Reply(
        content=content,
        tool_calls=tool_calls,
        usage={"prompt": 0, "completion": 0, "total": 0},
    )


SCENES = [
    {
        "title": "场景 1 · 单工具：一次调用就够",
        "why": "模型判断出只需要一个工具，参数也一次给对。",
        "question": "5 公里等于多少英里？",
        "max_steps": 8,
        "replies": [
            reply("这需要单位换算，不是算数。", [("convert_unit", {"value": 5, "from_unit": "km", "to_unit": "mi"})]),
            reply("5 公里约等于 3.11 英里（1 公里 = 0.621371 英里）。"),
        ],
    },
    {
        "title": "场景 2 · 一条消息里两个调用：多步编排",
        "why": "两个问题互不依赖，模型一次全提出；循环必须整条回填 assistant，再逐条追加结果。",
        "question": "现在北京时间几点？顺便算一下 128*3-24 是多少。",
        "max_steps": 8,
        "replies": [
            reply(
                "两个问题互不依赖，可以一起查。",
                [
                    ("get_current_time", {"timezone_name": "Asia/Shanghai"}),
                    ("calculate", {"expression": "128*3-24"}),
                ],
            ),
            reply("北京时间见上；128*3-24 = 360。"),
        ],
    },
    {
        "title": "场景 3 · 失败之后换策略：不要原样重试",
        "why": "工具返回「参数错误」而不是崩溃；模型据此换参数再试，而不是重复上一次调用。",
        "question": "1 秒差距（parsec）等于多少公里？",
        "max_steps": 8,
        "replies": [
            reply("先按最直接的写法试一次。", [("convert_unit", {"value": 1, "from_unit": "parsec", "to_unit": "km"})]),
            reply("这个单位不在换算表里，换成表里有的单位确认一下工具是好的。", [("convert_unit", {"value": 1, "from_unit": "km", "to_unit": "mi"})]),
            reply("工具不支持秒差距这种单位，我拿不到这个换算；工具本身是正常的（1 公里 = 0.621371 英里）。"),
        ],
    },
    {
        "title": "场景 4 · 步数用尽：跳过剩余调用，但仍要合法收尾",
        "why": "max_steps=1 时第二个调用被跳过，必须给该 tool_call_id 回一条「未执行」，否则真实接口会 400；收尾再给一次「只说话」的机会。",
        "question": "查一下杭州天气，再算 (7.8-5)*9/5。",
        "max_steps": 1,
        "replies": [
            reply(
                "先查天气和计算，两个都要。",
                [
                    ("get_weather", {"city": "杭州", "days": 1}),
                    ("calculate", {"expression": "(7.8-5)*9/5"}),
                ],
            ),
            reply("天气已经查到（见上一步）；换算那一步因为步数用完没有执行，所以给不出这个结果。"),
        ],
    },
]


def run_scene(scene: dict) -> None:
    model = ScriptedModel(scene["replies"])
    llm_client.chat = model
    printer = make_printer()

    def emit(event: dict) -> None:
        # 没有真模型时 traj.model 是空的，这里标清「谁在做决策」，
        # 免得看输出的人以为刚才真的调了一次大模型
        if event.get("type") == "start" and not event.get("model"):
            event["model"] = "脚本替身（非真实模型）"
        printer(event)

    print("=" * 78)
    print(scene["title"])
    print(f"为什么值得看：{scene['why']}")
    print(f"问题：{scene['question']}    （max_steps={scene['max_steps']}）")
    asyncio.run(
        run_agent(
            scene["question"],
            FunctionCallProvider(),
            max_steps=scene["max_steps"],
            emit=emit,
        )
    )
    print()


def main() -> int:
    print("\n【离线演示】模型是脚本替身，只用于验证「工具调用闭环」；")
    print("           真实问答请配置 LLM_API_KEY 后运行 main.py。\n")

    for scene in SCENES:
        run_scene(scene)

    print("=" * 78)
    print("四个场景都跑完：工具被真实执行（时间/换算/天气），轨迹与真实调用完全一致。")
    print("token 全为 0，因为没有真的调用模型。\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
