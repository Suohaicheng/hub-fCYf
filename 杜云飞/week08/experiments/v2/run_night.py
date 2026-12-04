#!/usr/bin/env python
"""夜间执行入口：等到 02:00:00 再开跑，08:00 后不再启动新 run。

为什么需要它
------------
用户要睡觉，2 点前任何 GPU 活动都会吵到人；但早上九点前必须出结果。
用「python 进程自己 sleep 到 2 点 → 顺次跑 runner → 补最后一次分析」把这段
时间锁死，中间不需要人（也不需要 agent）在场。

为什么不用 .ps1：作业 shell 里没有 pwsh 可执行文件（只有 Windows PowerShell），
PowerShell 脚本还得处理执行策略；python 跨 shell 稳定，且日志能自己 flush。
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PYEXE = sys.executable
LOG = HERE / "night.log"


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(cmd: list[str]) -> int:
    log("RUN " + " ".join(cmd))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "KMP_DUPLICATE_LIB_OK": "TRUE"}
    with open(LOG, "a", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    log(f"END exit={proc.returncode}")
    return proc.returncode


def main() -> int:
    target = datetime.now().replace(hour=2, minute=0, second=0, microsecond=0)
    wait = (target - datetime.now()).total_seconds()
    log(f"armed; sleeping {max(0, int(wait))}s until 02:00")
    while wait > 0:
        time.sleep(min(wait, 60))
        wait = (target - datetime.now()).total_seconds()

    log("queue start (deadline 08:00)")
    run([PYEXE, "experiments/v2/runner.py", "--plan", "experiments/v2/plan.json",
         "--all", "--deadline", "08:00"])

    # 收尾：再跑一次分析，把 P2 新 ckpt 也纳进来（失败不影响已有产物）
    log("final analysis")
    run([PYEXE, "experiments/v2/analyze.py",
         "--models", "experiments/v2/analysis_models.json",
         "--outdir", "experiments/v2/runs/analysis-final", "--split", "validation"])
    log("all done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
