"""停止服务：优先用 server.pid，其次按端口找 PID。"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8008
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def pids_on_port(port=PORT):
    try:
        out = subprocess.check_output(["netstat", "-ano"], text=True, errors="replace")
    except Exception:
        return []
    pids = []
    for line in out.splitlines():
        if f":{port} " in line and "LISTENING" in line:
            parts = line.split()
            if parts and parts[-1].isdigit():
                pids.append(int(parts[-1]))
    return pids


def main() -> int:
    os.chdir(ROOT)
    pids = set(pids_on_port())
    pid_file = ROOT / "search" / "server.pid"
    if pid_file.exists():
        try:
            pids.add(int(pid_file.read_text(encoding="utf-8").strip()))
        except ValueError:
            pass
    if not pids:
        print("服务没有在运行。")
        return 0
    for pid in pids:
        print(f"结束进程 {pid}")
        subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pid_file.unlink(missing_ok=True)
    print("已停止。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
