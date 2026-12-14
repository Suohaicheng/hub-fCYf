"""
Harness 主循环 —— 连接大模型和工具的核心胶水
"""
import json
from .tool import ToolRegistry
from .llm_client import LLMClient


class Harness:
    """
    简易 Harness：把"用户输入 → LLM → 可能调用工具 → 再喂给 LLM → 最终回答"这个循环跑起来。

    工作流程:
        1. 把用户输入作为第一条 user 消息
        2. 调 LLM，带上所有工具的 schema
        3. 如果 LLM 直接给了文本回答 → 返回（结束）
        4. 如果 LLM 返回了 tool_calls → 逐个执行工具，把结果作为 tool 消息追加
        5. 回到步骤 2，让 LLM 看到工具结果后再组织最终回答
        6. 防止死循环：最多跑 MAX_ROUNDS 轮
    """

    MAX_ROUNDS = 5

    def __init__(self, llm: LLMClient, registry: ToolRegistry):
        self.llm = llm
        self.registry = registry

    def run(self, user_input: str) -> str:
        # 初始化消息列表 —— 只有一条用户输入
        messages: list[dict] = [{"role": "user", "content": user_input}]

        for round_idx in range(1, self.MAX_ROUNDS + 1):
            # 1. 调大模型
            print(f"\n[Harness] 第 {round_idx} 轮 —— 请求大模型...")
            message = self.llm.chat(messages, tools=self.registry.get_schemas())

            # 2. 大模型直接给了文本回答 → 结束
            if not message.get("tool_calls"):
                print(f"[Harness] 第 {round_idx} 轮 —— 大模型直接返回答案")
                return message.get("content", "(空回答)")

            # 3. 大模型要调工具 → 先把 assistant 的请求记入消息历史
            print(f"[Harness] 第 {round_idx} 轮 —— 大模型请求调用工具: ", end="")
            messages.append(message)

            # 4. 逐个执行工具
            for call in message["tool_calls"]:
                func = call["function"]
                tool_name = func["name"]
                try:
                    args = json.loads(func["arguments"])
                except json.JSONDecodeError:
                    args = {}

                print(f"{tool_name}({args})")

                tool = self.registry.get(tool_name)
                if tool is None:
                    result = f"[错误] 未注册的工具: {tool_name}"
                else:
                    try:
                        result = tool.run(**args)
                    except Exception as e:
                        result = f"[工具执行异常] {type(e).__name__}: {e}"

                # 5. 把工具结果作为 tool 角色消息追加
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": str(result),
                })
                print(f"[Harness]   ↳ 工具返回: {result}")

        # 超过最大轮次 → 兜底
        return "(达到最大工具调用轮次，仍未得到最终答案)"
