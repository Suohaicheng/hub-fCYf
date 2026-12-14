"""从三个入口运行同样的句对，检查真实推理结果是否一致。"""

import asyncio
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

if __package__:
    from .function_call import dispatch_tool_calls
    from .matching import MODEL_NAME, TOOL_NAME, MatchResult
else:
    from function_call import dispatch_tool_calls
    from matching import MODEL_NAME, TOOL_NAME, MatchResult

PROJECT_DIR = Path(__file__).resolve().parent
TIMEOUT_SECONDS = 120.0


def _invoke_cli(arguments: dict[str, str], timeout: float = TIMEOUT_SECONDS) -> object:
    command = [sys.executable, "-B", "-X", "utf8", str(PROJECT_DIR / "cli.py")]
    command += ["--", arguments["sentence1"], arguments["sentence2"]]
    try:
        process = subprocess.run(
            command,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"子进程运行超时（{timeout:g} 秒）") from exc
    except OSError as exc:
        raise RuntimeError(f"子进程启动失败：{exc}") from exc

    if process.returncode:
        detail = process.stderr.strip() or "标准错误为空"
        raise RuntimeError(f"子进程退出码为 {process.returncode}：{detail}")
    if not process.stdout.strip():
        raise RuntimeError("标准输出为空")
    try:
        return json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        # CLI 按行返回 JSON，启动器或本地依赖有时也会向同一个流写诊断信息。
        results = []
        for line in process.stdout.splitlines():
            try:
                result = _validate_result(json.loads(line))
            except ValueError:
                continue
            if result not in results:
                results.append(result)
        if len(results) == 1:
            return results[0]
        if results:
            raise RuntimeError("标准输出包含多条不同的模型结果") from exc
        raise RuntimeError(
            f"标准输出没有有效 JSON 结果（第 {exc.lineno} 行，第 {exc.colno} 列）"
        ) from exc


def _mcp_error_detail(error: BaseException, timeout: float) -> str:
    if isinstance(error, BaseExceptionGroup):
        return "，".join(_mcp_error_detail(reason, timeout) for reason in error.exceptions)
    if isinstance(error, TimeoutError):
        return f"超时（{timeout:g} 秒）"
    if str(error) == "Connection closed":
        return "连接已断开"
    return str(error) or type(error).__name__


async def _invoke_mcp(requests: list[dict[str, str]], timeout: float = TIMEOUT_SECONDS) -> list[object]:
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as exc:
        raise RuntimeError("无法导入 MCP SDK，请在当前 Python 环境安装 week09 的依赖") from exc

    # SDK 只默认继承部分环境变量，因此单独转发 CUDA 可见设备设置。
    visible_devices = os.getenv("CUDA_VISIBLE_DEVICES")
    gpu_env = None if visible_devices is None else {"CUDA_VISIBLE_DEVICES": visible_devices}
    server = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-X", "utf8", str(PROJECT_DIR / "mcp_server.py")],
        env=gpu_env,
    )
    phase = "启动子进程"
    try:
        async with asyncio.timeout(timeout) as startup:
            async with stdio_client(server) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    startup.reschedule(None)
                    phase = "初始化会话"
                    async with asyncio.timeout(timeout):
                        await session.initialize()

                    phase = "发现工具"
                    async with asyncio.timeout(timeout):
                        tools = await session.list_tools()
                    if not any(tool.name == TOOL_NAME for tool in tools.tools):
                        raise RuntimeError(f"未找到工具 {TOOL_NAME}")

                    results = []
                    for index, arguments in enumerate(requests, start=1):
                        phase = f"调用工具（样例 {index}）"
                        async with asyncio.timeout(timeout):
                            reply = await session.call_tool(TOOL_NAME, arguments=arguments)
                        if reply.isError:
                            details = [item.text for item in reply.content if item.type == "text"]
                            raise RuntimeError("，".join(details) or "工具返回错误，错误内容为空")
                        if not reply.structuredContent:
                            raise RuntimeError("工具返回的结构化结果为空")
                        results.append(reply.structuredContent)
                    phase = "关闭会话"
                    return results
    except Exception as exc:
        raise RuntimeError(f"{phase}失败：{_mcp_error_detail(exc, timeout)}") from exc


def _invoke_function_calls(requests: list[dict[str, str]]) -> list[MatchResult]:
    calls = [
        {
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": TOOL_NAME, "arguments": json.dumps(arguments, ensure_ascii=False)},
        }
        for index, arguments in enumerate(requests, start=1)
    ]
    return dispatch_tool_calls(calls)


def _validate_result(result: object) -> MatchResult:
    if result is None or result == {}:
        raise ValueError("返回结果为空")
    if not isinstance(result, dict) or result.keys() != MatchResult.__required_keys__:
        raise ValueError("结果须包含 score、threshold、label 和 model")
    for field in ("score", "threshold"):
        value = result[field]
        if type(value) not in (int, float) or not -1.0 <= value <= 1.0:
            raise ValueError(f"{field} 必须是 [-1, 1] 范围内的数值")
    if result["model"] != MODEL_NAME:
        raise ValueError(f"模型标识错误：{result['model']!r}")
    label = result["label"]
    if type(label) is not int or label != int(result["score"] >= result["threshold"]):
        raise ValueError(f"分类标签与分数或阈值不一致：{label!r}")
    return cast(MatchResult, result)


def main() -> int:
    try:
        sentence1 = input("请输入第一句话：")
        sentence2 = input("请输入第二句话：")
    except EOFError:
        print("\n输入提前结束，请输入两句话。", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已取消输入。", file=sys.stderr)
        return 130

    if not sentence1.strip() or not sentence2.strip():
        print("两句话都必须是非空文本。", file=sys.stderr)
        return 1

    arguments = {"sentence1": sentence1, "sentence2": sentence2}
    runners = {
        "CLI": lambda: [_invoke_cli(arguments)],
        "MCP": lambda: asyncio.run(_invoke_mcp([arguments])),
        "function_call": lambda: _invoke_function_calls([arguments]),
    }
    validated: dict[str, MatchResult] = {}
    for name, run in runners.items():
        try:
            responses = run()
            if len(responses) != 1:
                raise ValueError(f"应返回 1 条结果，实际收到 {len(responses)} 条")
            result = _validate_result(responses[0])
        except Exception as exc:
            print(f"{name} 验证失败：{exc}", file=sys.stderr)
        else:
            validated[name] = result
            print(f"{name} {json.dumps([result])}", flush=True)

    if len(validated) != len(runners):
        return 1
    baseline = validated["function_call"]
    for name in ("CLI", "MCP"):
        result = validated[name]
        same_fields = all(result[key] == baseline[key] for key in ("model", "threshold", "label"))
        same_score = math.isclose(result["score"], baseline["score"], rel_tol=0, abs_tol=1e-6)
        if not (same_fields and same_score):
            print(f"{name} 与 function_call 的结果不一致", file=sys.stderr)
            return 1

    print("三个入口的文本匹配结果一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
