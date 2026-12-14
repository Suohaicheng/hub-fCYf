"""FastAPI + SSE：三种模式共用一个网页和轨迹格式。"""
import asyncio
import json
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent_app import llm
from agent_app.modes import run_mode

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="金融公告事件 Agent")


class RunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    mode: str = "function_call"
    max_steps: int = Field(default=6, ge=1, le=12)


@app.get("/")
def home():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "model": llm.model_name(),
            "llm_configured": bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")),
            "bert_linear_exists": (ROOT.parents[1] / "week07" / "diyCode" / "outputs" / "bert_linear.pt").exists()}


@app.post("/api/run")
async def run(req: RunRequest):
    async def stream():
        queue = asyncio.Queue()

        def emit(event):
            queue.put_nowait(event)

        async def worker():
            try:
                await run_mode(req.question, req.mode, max_steps=req.max_steps, emit=emit)
            except Exception as exc:
                emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            finally:
                emit({"type": "end"})

        task = asyncio.create_task(worker())
        try:
            while True:
                event = await queue.get()
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                if event["type"] == "end":
                    break
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
