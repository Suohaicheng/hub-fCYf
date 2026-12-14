# -*- coding: utf-8 -*-
"""零依赖 Web 演示：标准库 HTTP 服务 + 单页控制台。"""
from __future__ import annotations

import argparse
import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .factory import build_agent, health

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "static" / "index.html"
START = time.time()
EXAMPLES = [
    {
        "label": "精确计算",
        "query": "计算 23、45、67、89、12 的平均数和标准差",
        "hint": "calculator",
    },
    {
        "label": "文本统计",
        "query": "统计这段话有多少字：人工智能正在改变我们的工作方式。",
        "hint": "text_stats",
    },
    {
        "label": "知识库",
        "query": "介绍一下杭州",
        "hint": "knowledge_search",
    },
    {
        "label": "模型问答",
        "query": "请解释一下什么是 NLP",
        "hint": "local_lm",
    },
    {
        "label": "组合任务",
        "query": "计算 200 打 8 折后的价格，并用一句话说明",
        "hint": "calculator + local_lm",
    },
]


class Handler(BaseHTTPRequestHandler):
    server_version = "week9-agent/1.0"
    agent = None
    verbose = False

    # ---------- 路由 ----------
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_bytes(INDEX.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        if path == "/api/health":
            payload = health(self.agent)
            payload["uptime_s"] = round(time.time() - START, 1)
            payload["examples"] = EXAMPLES
            self._send_json(payload)
            return
        if path == "/api/tools":
            self._send_json({"tools": self.agent.tools.specs()})
            return
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/chat":
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 64 * 1024:
            self._send_json({"error": "请求体为空或超过 64KB"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            message = str(payload.get("message", "")).strip()
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json({"error": "请求必须是 UTF-8 JSON"}, HTTPStatus.BAD_REQUEST)
            return
        if not message:
            self._send_json({"error": "message 不能为空"}, HTTPStatus.BAD_REQUEST)
            return
        if len(message) > 2000:
            self._send_json({"error": "问题过长（上限 2000 字）"}, HTTPStatus.BAD_REQUEST)
            return

        try:
            result = self.agent.run(message)
        except Exception as exc:
            self._send_json(
                {"error": f"{type(exc).__name__}: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        self._send_json({"ok": True, "result": result.to_dict()})

    # ---------- 工具 ----------
    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _send_bytes(self, body: bytes, content_type: str,
                    status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def log_message(self, fmt: str, *args) -> None:
        if self.verbose:
            super().log_message(fmt, *args)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="week9 Agent Web 控制台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--planner", default="auto", choices=["auto", "rules", "remote"])
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    Handler.agent = build_agent(
        model_path=args.model_path, device=args.device,
        planner=args.planner, max_steps=args.max_steps,
    )
    Handler.verbose = args.verbose
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"week9 Agent 控制台已启动：{url}")
    print(f"规划器：{health(Handler.agent)['planner']}，模型按需加载。Ctrl+C 退出。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
