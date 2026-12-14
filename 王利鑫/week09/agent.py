# -*- coding: utf-8 -*-
"""
week09 —— 一个基于 ReAct 的 DeepSeek Agent（终端对话版）

功能：
  * 从同目录 .env 读取 DeepSeek API 配置（Key / BaseURL / Model）
  * 把终端输入的对话交给 DeepSeek，实现多轮对话
  * 内置一个可注册的工具（get_weather，演示用，固定返回“晴天”）
  * 用 ReAct 方式（Thought → Action → Observation → Final Answer）驱动模型决策
  * 不涉及上下文压缩、对话轮数限制、长期记忆；输入“退出”结束

运行：
    pip install -r requirements.txt
    # 先编辑 .env 填入你的 DeepSeek API Key
    python agent.py
"""
import json
import os
import re
from pathlib import Path

import load_dotenv
import requests


# ---------------------------------------------------------------------------
# 配置：从 .env 读取（缺省给默认值）
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
ENV_PATH = SCRIPT_DIR / ".env"

load_dotenv.load_dotenv(ENV_PATH)

API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip()
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "5"))          # 单轮最多调用工具次数
TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0.7"))

EXIT_KEYWORDS = {"退出", "exit", "quit", "q", "再见", "拜拜"}

# ---------------------------------------------------------------------------
# 工具注册：一个简单的“注册表”，用装饰器把函数注册成 Agent 可用的工具
# ---------------------------------------------------------------------------
TOOLS = {}


def register_tool(name, description):
    """装饰器：把函数注册为 Agent 可调用的工具。"""
    def decorator(func):
        TOOLS[name] = {"name": name, "description": description, "func": func}
        return func
    return decorator


@register_tool("get_weather", "查询某个地点的天气。参数 location 为地点名称，可省略。")
def get_weather(location: str = "") -> str:
    """演示用工具：不管查哪里，固定返回“晴天”。"""
    loc = (location or "").strip() or "本地"
    return f"{loc} 的天气：晴天 ☀️"


# ---------------------------------------------------------------------------
# 提示词 / 模型调用 / ReAct 解析
# ---------------------------------------------------------------------------
def build_system_prompt() -> str:
    tool_desc = "\n".join(f"- {name}: {info['description']}" for name, info in TOOLS.items())
    return f"""你是一个能调用工具的智能助手。请严格按 ReAct 格式逐步推理并作答。

## 可用工具
{tool_desc}

## 回答格式（每次只输出下面两种之一）
需要调用工具时，只输出三行：
Thought: 简述你现在想做什么
Action: 工具名
Action Input: 参数（纯文本，例如“北京”；没有参数就留空）

已经可以回答用户时，只输出两行：
Thought: 简述你的结论
Final Answer: 给用户的最终回答

## 规则
1. 需要查询天气等信息时，必须先调用对应工具，拿到 Observation 后再作答。
2. 得到 Observation 后，基于它给出 Final Answer，不要编造工具结果。
3. 不要调用与当前任务无关的工具。
4. 全程用中文回答。"""


def call_deepseek(messages, retries=3):
    """调用 DeepSeek 的 OpenAI 兼容接口，返回 assistant 文本。"""
    last_err = None
    try:
        resp = requests.post(
            f"{BASE_URL.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}",
                     "Content-Type": "application/json"},
            json={"model": MODEL, "messages": messages, "temperature": TEMPERATURE},
            timeout=120,
        )
        if resp.status_code != 200:
            print(f"  [API错误] HTTP {resp.status_code}: {resp.text[:500]}")
            resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]
        return msg.get("content") or msg.get("reasoning_content") or ""
    except requests.exceptions.RequestException as e:
        last_err = e
    raise last_err


def parse_react(text):
    """解析模型输出，返回 ('action', 工具名, 参数) / ('final', 答案) / ('text', 原文)。"""
    action = None
    action_input_lines = []
    final_answer_lines = []
    mode = None          # 当前正在收集哪个 section：'input' / 'final'

    for line in text.splitlines():
        stripped = line.strip()

        m_final = re.match(r"Final\s*Answer\s*[:：]\s*(.*)", stripped)
        m_action = re.match(r"Action\s*[:：]\s*(.*)", stripped)
        m_input = re.match(r"Action\s*Input\s*[:：]\s*(.*)", stripped)
        m_other = re.match(r"(Thought|Observation)\s*[:：]", stripped)

        if m_final:
            mode = "final"
            if m_final.group(1).strip():
                final_answer_lines.append(m_final.group(1))
        elif m_action:
            action = m_action.group(1).strip()
            mode = None
        elif m_input:
            mode = "input"
            if m_input.group(1).strip():
                action_input_lines.append(m_input.group(1))
        elif m_other:
            mode = None
        else:
            # 普通行归属到当前 section（支持 Action Input / Final Answer 换行续写）
            if mode == "input":
                action_input_lines.append(line)
            elif mode == "final":
                final_answer_lines.append(line)

    if final_answer_lines:
        return ("final", "\n".join(final_answer_lines).strip())
    if action:
        return ("action", action, "\n".join(action_input_lines).strip())
    return ("text", text.strip())


def extract_location(raw):
    """把 Action Input 变成地点字符串：支持纯文本或 JSON（{location/city}）。"""
    raw = raw.strip().strip("`\"' ")
    if not raw:
        return ""
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return str(data.get("location") or data.get("city") or "")
    except (json.JSONDecodeError, TypeError):
        pass
    return raw


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run():
    if not API_KEY or API_KEY.startswith("sk-你的"):
        print("[错误] 未读取到有效的 DEEPSEEK_API_KEY，请先编辑 .env 填入你的 DeepSeek API Key。")
        return

    system = build_system_prompt()
    history = [{"role": "system", "content": system}]      # 干净的多轮对话历史

    print("=" * 60)
    print("DeepSeek ReAct Agent")
    print(f"  base_url = {BASE_URL}")
    print(f"  model    = {MODEL}")
    print(f"  工具      = {', '.join(TOOLS)}")
    print("输入“退出”结束对话。")
    print("=" * 60)

    while True:
        try:
            user_input = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[退出] 已结束对话。")
            break

        if not user_input:
            continue
        if user_input.lower() in EXIT_KEYWORDS or user_input == "退出":
            print("[退出] 已结束对话。")
            break

        # 本轮临时上下文 = 历史 + 当前用户输入 +（ReAct 中间过程，后面追加）
        turn = list(history) + [{"role": "user", "content": user_input}]
        answered = False

        for _ in range(MAX_STEPS):
            try:
                reply = call_deepseek(turn)
            except Exception as e:
                print(f"  [错误] 调用 DeepSeek 失败: {e}")
                break

            kind, *rest = parse_react(reply)

            if kind == "action":
                name, raw = rest
                if name not in TOOLS:
                    obs = f"工具不存在：{name}，可用工具：{', '.join(TOOLS)}"
                else:
                    arg = extract_location(raw)
                    obs = TOOLS[name]["func"](arg)
                    print(f"  🔧 调用工具 {name}({arg!r}) → {obs}")
                # 把模型的“思考+动作”和工具结果一起喂回去，继续下一轮推理
                turn.append({"role": "assistant", "content": reply})
                turn.append({"role": "user", "content": f"Observation: {obs}"})
                continue

            # final 或纯文本 → 作为最终回复
            answer = rest[0] if kind == "final" else reply.strip()
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": answer})
            print(f"\n助手: {answer}")
            answered = True
            break

        if not answered:
            print("  [提示] 达到单轮最大工具调用次数或调用失败，请重新提问。")


if __name__ == "__main__":
    run()
