"""
入口脚本 —— 启动 Harness + 计算器，和大模型交互
"""
import sys

import config
from harness import ToolRegistry, LLMClient, Harness
from calculator import CalculatorTool


def main():
    # 1. 检查 API Key
    if not config.API_KEY:
        print("[错误] 未检测到环境变量 DEEPSEEK_KEY，请先设置后再运行")
        print("  Windows PowerShell 示例: $env:DEEPSEEK_KEY='你的key'")
        sys.exit(1)

    # 2. 初始化工具注册表并注册计算器
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    print(f"[Harness] 已注册工具: {registry.list_tools()}")

    # 3. 初始化 LLM 客户端
    llm = LLMClient(
        api_key=config.API_KEY,
        base_url=config.BASE_URL,
        model=config.MODEL,
    )
    print(f"[Harness] LLM: {config.MODEL} @ {config.BASE_URL}")

    # 4. 初始化 Harness
    harness = Harness(llm, registry)

    # 5. 交互式循环
    print("\n=== Harness 已启动，输入 q 退出 ===\n")
    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break

        if not user_input:
            continue
        if user_input.lower() == "q":
            print("再见")
            break

        reply = harness.run(user_input)
        print(f"\n助手: {reply}")


if __name__ == "__main__":
    main()
