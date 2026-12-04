"""双击启动的入口（由 start_search.bat 调用）。

做四件事：检测端口 -> 起 uvicorn（后台）-> 等就绪 -> 开浏览器。
用 Python 而不是纯 batch：批处理的中文编码/引号在 cmd 里太容易出问题。
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8008
URL = f"http://127.0.0.1:{PORT}/"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def port_open(port=PORT, host="127.0.0.1") -> bool:
    s = socket.socket()
    s.settimeout(0.5)
    try:
        return s.connect_ex((host, port)) == 0
    finally:
        s.close()


def wait_ready(timeout=180) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/stats", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def main() -> int:
    os.chdir(ROOT)
    if port_open():
        print(f"[提示] 服务已在运行：{URL}")
        webbrowser.open(URL)
        return 0

    log = ROOT / "search" / "server.log"
    err = ROOT / "search" / "server.err"
    print("[1/3] 启动服务（模型加载约 40-60 秒）...")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "KMP_DUPLICATE_LIB_OK": "TRUE"}
    with open(log, "w", encoding="utf-8") as fo, open(err, "w", encoding="utf-8") as fe:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "search.app:app",
             "--host", "127.0.0.1", "--port", str(PORT)],
            cwd=str(ROOT), stdout=fo, stderr=fe, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    (ROOT / "search" / "server.pid").write_text(str(proc.pid), encoding="utf-8")

    print("[2/3] 等待就绪...")
    if not wait_ready():
        print("[错误] 启动超时，请看 search/server.err")
        print(open(err, encoding="utf-8", errors="replace").read()[-800:])
        return 1

    print(f"[3/3] 就绪：{URL}  （后台：{URL}admin）")
    webbrowser.open(URL)
    print("停止服务请双击 stop_search.bat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
