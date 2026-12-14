"""Web 接口层：接收计算请求、用 SSE 推送进度、查询与下载本地轨迹。

前端只负责输入和展示，真正的模型调用与计算统一交给 agent.run_agent。
生产构建后，本服务也会提供 frontend/dist 中的 React 页面和静态资源。
"""
import asyncio
import json
import re
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from calculator import agent, llm
from calculator.tools import tool_specs

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "frontend" / "dist"
app = FastAPI(title="Calculator Lab · Function Calling / MCP / CLI")


class Calculation(BaseModel):
    """请求参数校验；Literal 拒绝未知模式，Field 限制问题长度和最大工具次数。"""
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["function_call", "mcp", "cli"] = "function_call"
    max_steps: int = Field(default=16, ge=1, le=32)


@app.get("/api/health")
def health():
    """返回服务和配置状态；configured 仅表示存在密钥，不代表远程模型一定可用。"""
    return {"ok": True, "configured": llm.configured(), "model": llm.model_name()}


@app.get("/api/tools")
def tools():
    """给网页展示运算目录；每次运行实际提供给模型的 schema 另存于 transport_ready 事件。"""
    return tool_specs()


@app.get("/api/trajectories")
def history():
    """只读取最近 100 条摘要，完整消息和步骤在单条轨迹接口读取。"""
    rows = []
    if agent.TRACE_DIR.exists():
        paths = sorted(agent.TRACE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in paths[:100]:
            try:
                trace = json.loads(path.read_text(encoding="utf-8"))
                rows.append({key: trace.get(key) for key in
                             ("id", "question", "mode", "status", "created_at", "final_answer", "total_ms")})
            except (OSError, ValueError):
                continue
    return rows


@app.get("/api/trajectories/{trace_id}")
def trajectory(trace_id: str, download: bool = False):
    """查看或下载同一份轨迹；限制为 UUID 十六进制格式，避免把请求当作任意文件路径。"""
    if not re.fullmatch(r"[a-f0-9]{32}", trace_id):
        raise HTTPException(404, "轨迹不存在")
    path = agent.TRACE_DIR / f"{trace_id}.json"
    if not path.is_file():
        raise HTTPException(404, "轨迹不存在")
    return FileResponse(path, media_type="application/json",
                        filename=f"trajectory-{trace_id}.json" if download else None)


@app.post("/api/calculate")
async def calculate(req: Calculation):
    """POST 发起计算并持续返回 SSE；一个 data 事件对应一条 JSON 进度。"""
    question = req.question.strip()
    if not question:
        raise HTTPException(422, "请输入计算内容")
    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event):
        # Agent 在后台线程运行；通过线程安全接口把事件送回 Web 事件循环的队列。
        loop.call_soon_threadsafe(queue.put_nowait, event)

    async def worker():
        try:
            # 同步 Agent 会建立自己的异步循环；放到工作线程，避免嵌套运行 Web 的事件循环。
            await asyncio.to_thread(agent.run_agent, question, req.max_steps, emit, mode=req.mode)
        except Exception:
            emit({"type": "error", "message": "轨迹保存失败，请检查 outputs 目录的磁盘空间和写入权限"})
        finally:
            # None 是队列结束标记，确保异常时 SSE 连接也能退出，不让网页永远等待。
            emit(None)

    # 集合保留后台任务引用，完成后自动移除；浏览器断开不主动取消计算和轨迹保存。
    task = asyncio.create_task(worker())
    app.state.workers.add(task)
    task.add_done_callback(app.state.workers.discard)

    async def stream():
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=15)
            except asyncio.TimeoutError:
                # SSE 注释作为心跳，不是计算步骤；避免模型响应较慢时连接长时间没有数据。
                yield ": heartbeat\n\n"
                continue
            if event is None:
                break
            # SSE 使用空行分隔事件；前端按 \n\n 分帧，因此这里必须保留两个换行。
            yield f"data: {json.dumps(event, ensure_ascii=False, allow_nan=False)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


app.state.workers = set()


@app.get("/")
def index():
    if not (DIST / "index.html").exists():
        raise HTTPException(503, "请先在 frontend 中安装依赖并执行 npm run build，或使用开发服务器")
    return FileResponse(DIST / "index.html")


if (DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")
