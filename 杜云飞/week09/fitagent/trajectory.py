"""轨迹数据结构：一次问答的全过程记录。

三种接法共用同一份 Step 结构，这是「前端与评测只写一遍」的前提。
评测只看这个 dict，不看它是怎么被生产出来的。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Step:
    """一步：模型想了什么（thought）、做了什么（tool+args）、看到了什么（observation）。"""

    step: int
    thought: str                      # ReAct 的 Thought：调用前模型说的话
    tool: str                         # ReAct 的 Action：工具名
    args: dict                        # 工具参数
    observation: str                  # ReAct 的 Observation：工具返回的原文
    ok: bool = True                   # 这次调用成功了吗
    error_type: str | None = None     # empty / exec_error / timeout / param_error
    latency_ms: int = 0               # 工具耗时
    tokens: dict = field(default_factory=dict)   # 该轮 token 用量

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    """一条完整轨迹。"""

    question: str
    mode: str                         # function_call / cli / mcp / no_tools
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict = field(default_factory=dict)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    @property
    def tool_names(self) -> list[str]:
        return [s.tool for s in self.steps]

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "mode": self.mode,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens or {},
        }
