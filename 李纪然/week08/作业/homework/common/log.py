"""
训练日志三件套 + 通用小工具

每次运行产物（都在 outputs/logs/ 下）：
  <run>_train.json    配置 + 每个 epoch 的指标/耗时 + 总结（画曲线、写报告都读它）
  <run>_steps.jsonl   每 log_every 步一行（loss / lr），逐 step loss 曲线
  <run>_console.log   本次运行的全部屏幕输出（stdout/stderr 双写）

为什么单独成模块：本次作业要跑 7 组实验，日志命名与字段统一，
后面 make_report.py 才能无脑遍历 outputs/results 与 outputs/logs 生成对比表。
"""

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common.paths import LOG_DIR


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def human_time(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


class _Tee:
    """把 stdout/stderr 同时写进 console.log，终端仍然能看到进度条"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


class TrainLogger:
    def __init__(self, run_name: str, config: dict, log_every: int = 50):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self.config = config
        self.log_every = log_every
        self.epochs: list[dict] = []
        self.start = time.time()

        self.path_json = LOG_DIR / f"{run_name}_train.json"
        self.path_steps = LOG_DIR / f"{run_name}_steps.jsonl"
        self.path_console = LOG_DIR / f"{run_name}_console.log"

        # steps.jsonl 每次运行重写，避免追加到上一次的结果里
        self.path_steps.write_text("", encoding="utf-8")

        self._console = open(self.path_console, "w", encoding="utf-8")
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        sys.stdout = _Tee(self._stdout, self._console)
        sys.stderr = _Tee(self._stderr, self._console)

        self.log(f"[run] {run_name}")
        self.log(f"[config] {json.dumps(config, ensure_ascii=False)}")

    # ── 基础输出 ──────────────────────────────────────────────────────
    def log(self, msg: str):
        print(msg)

    def log_step(self, epoch: int, step: int, loss: float, lr: float):
        if step % self.log_every != 0:
            return
        with open(self.path_steps, "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": epoch, "step": step,
                                "loss": round(float(loss), 6),
                                "lr": float(lr)}) + "\n")

    def log_epoch(self, **record):
        self.epochs.append(record)
        self.log(f"[epoch] {json.dumps(record, ensure_ascii=False)}")

    def finalize(self, **summary):
        payload = {
            "run": self.run_name,
            "config": self.config,
            "epochs": self.epochs,
            "summary": summary,
            "wall_time_s": round(time.time() - self.start, 1),
        }
        self.path_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.log(f"[summary] {json.dumps(summary, ensure_ascii=False)}")
        self.log(f"[done] wall={human_time(time.time() - self.start)} -> {self.path_json}")

    def close(self):
        sys.stdout = self._stdout
        sys.stderr = self._stderr
        self._console.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
