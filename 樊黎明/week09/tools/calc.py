"""
系统计算器工具：把算术表达式交给 Windows 自带的 PowerShell 计算。

为什么不让模型心算：
  算术是模型最容易「看着对、实际错」的环节。5+3 这种它多半能答对，
  但位数一多就会飘。把计算交给系统工具，结果可复现、可验证——
  这是本讲「工具是模型的确定性地基」的最小样例。

安全边界（和 CLI 模式同一套思路）：
  表达式只允许数字、空格和 + - * / ( ) . %，先校验再进子进程，
  不把用户输入当 shell 自由文本拼接，避免命令注入。
"""

import re
import subprocess
import time

from . import messages

_ALLOWED_RE = re.compile(r"^[0-9\s+\-*/().%]+$")
MAX_LEN = 200
TIMEOUT_S = 10

# __EXPR__ 是占位符，用替换而不是 str.format：
# PowerShell 脚本本身带 { }，走 format 会被当成占位符。
_POWERSHELL_TEMPLATE = """$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
try {
    $r = (__EXPR__)
    if ($null -eq $r) { Write-Output 'ERROR: 表达式没有返回值'; exit 2 }
    Write-Output $r.ToString([Globalization.CultureInfo]::InvariantCulture)
} catch {
    Write-Output ('ERROR: ' + $_.Exception.Message)
    exit 1
}"""


def calculate(expression: str) -> dict:
    started = time.perf_counter()
    expr = (expression or "").strip()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    def _fail(content: str, error_type: str = "exec_error") -> dict:
        result.update(content=content, error_type=error_type,
                      latency_ms=int((time.perf_counter() - started) * 1000))
        return result

    if not expr:
        return _fail(messages.param_block(
            "calculate", "expression", "非空算术表达式", expr, example="5+3"))
    if len(expr) > MAX_LEN:
        return _fail(messages.param_block(
            "calculate", "expression", f"长度不超过 {MAX_LEN} 个字符", expr[:30] + "..."))
    if not _ALLOWED_RE.match(expr):
        return _fail(messages.param_block(
            "calculate", "expression", "只含数字与 + - * / ( ) . % 的算术式",
            expr, example="5+3 或 (12.5*4)/2"))

    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             _POWERSHELL_TEMPLATE.replace("__EXPR__", expr)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=TIMEOUT_S,
        )
    except FileNotFoundError:
        return _fail(messages.fail_block(
            "计算", "找不到 Windows 自带的 PowerShell，无法执行计算。",
            next_steps=["确认当前系统是 Windows 且 powershell 在 PATH 中",
                        "仍不可用就改用本地 Python 计算"]))
    except subprocess.TimeoutExpired:
        return _fail(messages.fail_block(
            "计算", f"计算超时（超过 {TIMEOUT_S} 秒）。",
            next_steps=["缩小表达式后重试", "仍超时就如实说明计算失败"]),
            error_type="timeout")

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    elapsed = int((time.perf_counter() - started) * 1000)

    if proc.returncode != 0 or not out or out.startswith("ERROR:"):
        detail = (out or err or "无输出").rstrip("。.")
        return _fail(messages.fail_block(
            "计算", f"系统计算器执行失败：{detail}。",
            next_steps=["检查表达式是否为合法算术式，如 5+3",
                        "括号、运算符要成对且完整"]), error_type="exec_error")

    result.update(
        ok=True,
        content=messages.ok_block(
            "计算", f"{expr} = {out}",
            items=[f"表达式 {expr}", f"结果 {out}"],
            source="Windows PowerShell（系统自带）",
            as_of=messages.now_str(),
            note="结果由系统工具算出，直接使用，不要再自行心算或改写。",
        ),
        latency_ms=elapsed,
        data={"expression": expr, "result": out},
    )
    return result
