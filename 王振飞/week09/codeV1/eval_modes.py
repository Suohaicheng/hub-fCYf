"""真实模型对比检查：用同一问题分别运行三种模式，会产生真实模型请求费用。

检查最后一次成功工具结果是否为 16，并要求 Agent 正常收尾；这只是冒烟检查，
不代表已经全面评估模型的数学理解能力。详细执行过程保存在各自的轨迹文件中。
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from calculator.agent import run_agent
from calculator.providers import MODES


def evaluate(mode):
    """运行一个模式并提取摘要；不依赖模型最终回答的文字格式判断数值。"""
    trace = run_agent("(3 + 5) 的平方，再除以 4", mode=mode)
    successful = [s for s in trace["steps"] if s["ok"]]
    value = successful[-1]["value"] if successful else None
    return {"mode": mode, "status": trace["status"], "value": value,
            "passed": trace["status"] == "completed" and value == 16,
            "tools": [s["tool"] for s in trace["steps"]], "trace_id": trace["id"],
            "total_ms": trace["total_ms"], "error": trace.get("error")}


if __name__ == "__main__":
    # 三条计算互相独立，各自使用独立轨迹 ID 和工具会话，可并发执行以减少等待。
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(evaluate, MODES))
    output = Path(__file__).resolve().parent / "outputs" / "mode_comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for result in results:
        print(f"{result['mode']}: passed={result['passed']} value={result['value']} "
              f"steps={len(result['tools'])} trace_id={result['trace_id']}")
    raise SystemExit(0 if all(r["passed"] for r in results) else 1)
