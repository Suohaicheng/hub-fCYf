"""
统一轨迹格式：一次问答 = 若干 Step + 一个 final_answer。

为什么单独定义：
  命令行、前端、评测脚本都要读同一份结构。各写一份，就会出现
  「命令行按字段 A 统计、评测按字段 B 统计」，两边数字对不上。
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

# 失败类型做成有限枚举，而不是自由文本：
# 前端要按类型上色，评测要按类型算恢复率，自由文本一定会漂移。
#   exec_error  接口/进程出错，或参数不合法
#   empty       接口正常，但确实没有这个数据
#   timeout     超时
#   budget      模型要求调用，但步数已经用尽，未真正执行
ERROR_TYPES = ("exec_error", "empty", "timeout", "budget")


@dataclass
class Step:
    """一次「模型决策 -> 工具执行 -> 拿到观察」的完整往返。"""

    step: int
    thought: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    error_type: Optional[str] = None
    latency_ms: int = 0
    tokens: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    """一次完整问答的轨迹。"""

    question: str
    mode: str
    model: str = ""
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict[str, int] = field(default_factory=dict)
    skipped_calls: int = 0

    def add(self, step: Step) -> None:
        self.steps.append(step)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.steps if not s.ok)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "mode": self.mode,
            "model": self.model,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens,
            "step_count": self.step_count,
            "error_count": self.error_count,
            "skipped_calls": self.skipped_calls,
        }
