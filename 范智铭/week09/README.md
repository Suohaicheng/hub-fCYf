# Week09 项目：简易 Harness + 计算器工具调用

## 一、项目目标

实现一个最小可运行的 **大模型工具调用（Tool Use / Function Calling）Demo**，帮助理解现代 Agent 框架（如 Harness）的核心工作原理。

核心场景：**用户用自然语言提问 → 大模型判断是否需要调用计算器 → Harness 执行调用 → 结果返回给大模型 → 大模型组织最终回答**。

---

## 二、什么是 Harness（简易版）

在本项目中，**Harness 不是指完整的 Agent 框架**，而是指一层"胶水代码"，负责连接大模型和外部工具。它的职责极简：

```
┌──────────┐    1. 发送 prompt + 工具描述     ┌─────────────┐
│          │ ──────────────────────────────→  │             │
│  Harness │    4. 返回最终回答               │  大模型 API  │
│          │ ←──────────────────────────────   │             │
└────┬─────┘                                  └─────────────┘
     │
     │ 2. 大模型返回 tool_call 请求
     │ 3. Harness 执行工具，拿到结果
     ↓
┌──────────────┐
│  计算器工具   │
└──────────────┘
```

**Harness 三个核心组件：**

| 组件 | 职责 |
|------|------|
| `ToolRegistry` | 注册所有可用工具，管理工具的 name / description / parameters schema |
| `LLMClient` | 封装大模型 API 调用，负责发送 messages、解析 tool_call 返回 |
| `Harness` | 主循环：组装 prompt → 调 LLM → 检测 tool_call → 执行工具 → 把结果喂回 LLM → 输出 |

---

## 三、项目结构

```
week09/
├── requirements.txt
├── README.md               ← 本项目文档
├── main.py                 ← 入口，演示完整流程
├── calculator.py           ← 计算器工具实现
├── harness/
│   ├── __init__.py
│   ├── tool.py             ← Tool 基类 + ToolRegistry
│   ├── llm_client.py       ← 大模型 API 封装
│   └── harness.py          ← Harness 主循环
└── config.py               ← API Key、模型名等配置
```

---

## 四、各模块详细设计

### 4.1 计算器工具 (`calculator.py`)

为什么选计算器？——确定性强、易验证、不需要任何外部依赖。

```python
def calculate(expression: str) -> float:
    """
    安全计算数学表达式。
    支持 + - * / ( ) 和小数点，不支持变量、函数调用。
    使用 Python ast 模块做安全校验，不直接 eval。

    示例:
        calculate("2 + 3 * 4")  →  14.0
        calculate("(10 - 2) / 3")  →  2.666...
    """
```

同时暴露一个 **tool 描述字典**，供 Harness 注册时使用：

```python
CALCULATOR_TOOL = {
    "name": "calculator",
    "description": "当需要计算数学表达式时使用此工具，例如用户问'23*47等于多少'",
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的数学表达式字符串"
            }
        },
        "required": ["expression"]
    }
}
```

### 4.2 Tool 基类与注册中心 (`harness/tool.py`)

```python
class Tool:
    """工具基类，所有工具继承此类"""
    name: str
    description: str
    parameters: dict

    def run(self, **kwargs) -> str:
        """执行工具，返回字符串结果（大模型只能接收文本）"""
        raise NotImplementedError

class ToolRegistry:
    """工具注册表"""
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool): ...      # 注册工具
    def get(self, name: str) -> Tool: ...     # 按名称获取
    def get_schemas(self) -> list[dict]: ...  # 返回所有工具的 JSON Schema 列表
```

### 4.3 LLM 客户端 (`harness/llm_client.py`)

封装对大模型 API 的调用。本项目使用 **OpenAI 兼容格式**（这样可以适配多种模型：OpenAI、DeepSeek、豆包、本地 vLLM 等）。

```python
class LLMClient:
    def __init__(self, api_key: str, base_url: str, model: str): ...

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None
    ) -> dict:
        """
        发送请求，返回完整的 response.choices[0].message 对象。

        返回值可能包含：
        - content: str              # 普通文本回答
        - tool_calls: list[dict]     # 工具调用请求
        """
```

关键：当传入 `tools` 参数时，大模型会根据用户问题自主决定是否调用工具。返回的 `tool_calls` 结构大致为：

```json
{
  "tool_calls": [{
    "id": "call_xxx",
    "type": "function",
    "function": {
      "name": "calculator",
      "arguments": "{\"expression\": \"2 + 3 * 4\"}"
    }
  }]
}
```

### 4.4 Harness 主循环 (`harness/harness.py`)

这是整个项目的核心，用伪代码描述：

```python
class Harness:
    def __init__(self, llm: LLMClient, registry: ToolRegistry): ...

    def run(self, user_input: str) -> str:
        messages = [{"role": "user", "content": user_input}]

        while True:
            # 1. 调大模型，带上所有工具的 schema
            response = self.llm.chat(messages, tools=self.registry.get_schemas())
            message = response["choices"][0]["message"]

            # 2. 如果大模型直接给了文本回答，结束
            if not message.get("tool_calls"):
                return message["content"]

            # 3. 大模型要调工具 → 执行
            messages.append(message)  # 把 assistant 的 tool_call 请求也记下来

            for call in message["tool_calls"]:
                tool_name = call["function"]["name"]
                args = json.loads(call["function"]["arguments"])

                tool = self.registry.get(tool_name)
                result = tool.run(**args)

                # 4. 把工具结果作为 tool 角色消息追加
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": str(result)
                })

            # 5. 循环回去，让大模型看到工具结果后再组织最终回答
```

### 4.5 入口 (`main.py`)

```python
def main():
    # 1. 初始化组件
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    llm = LLMClient(
        api_key=config.API_KEY,
        base_url=config.BASE_URL,
        model=config.MODEL
    )

    harness = Harness(llm, registry)

    # 2. 交互式循环
    print("Harness 已启动，输入 q 退出")
    while True:
        user_input = input("\n你: ")
        if user_input.lower() == "q":
            break
        reply = harness.run(user_input)
        print(f"助手: {reply}")
```

---

## 五、预期交互示例

```
你: 23 * 47 等于多少？
助手: 23 乘以 47 等于 1081。

你: 小明有 5 个苹果，每个 3.5 元，总共花了多少钱？
助手: 小明总共花了 17.5 元。

你: 你好，介绍一下自己
助手: 你好！我是一个通过 Harness 框架驱动的 AI 助手...（不需要调用计算器）

你: (15 + 27) * 3 再减去 42 是多少？
助手: 结果是 84。
```

---

## 六、技术要点

1. **JSON Schema 驱动**：工具的 `parameters` 必须符合 JSON Schema 规范，大模型才能正确理解参数结构
2. **消息历史不能丢**：每一轮 assistant 的 tool_call 和 tool 的返回结果都要追加到 `messages` 里，否则大模型会"失忆"
3. **结果必须是字符串**：大模型的 tool role 只接受文本，所以 `Tool.run()` 统一返回 `str`
4. **安全第一**：计算器不要直接 `eval`，用 `ast.parse` 校验后再执行，防止注入

---

## 七、扩展方向（有余力可以尝试）

- 支持多工具（如天气查询、单位换算），观察大模型如何选择
- 多轮对话：让 `messages` 在多次 `run()` 之间持久化
- 流式输出：接入 streaming API，实时打印大模型思考过程
- 成本控制：限制最大 tool_call 轮次，防止死循环
