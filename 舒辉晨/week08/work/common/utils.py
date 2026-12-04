# -*- coding: utf-8 -*-
"""公共工具：配置读取、路径解析、JSONL 读写、控制台日志复制。"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.json"


def load_config(path=None) -> dict:
    """读取 config.json。"""
    path = Path(path) if path else CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve(rel: str) -> Path:
    """把 config 里的相对路径解析为项目内绝对路径。"""
    p = Path(rel)
    return p if p.is_absolute() else (ROOT / p)


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(obj, path, indent=2):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class _Tee:
    """把 stdout 同时写到控制台和日志文件。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):
        return False


def tee_stdout(log_path):
    """开启 stdout 双写；返回原始 stdout 以便恢复。"""
    ensure_dir(Path(log_path).parent)
    f = open(log_path, "w", encoding="utf-8")
    original = sys.stdout
    sys.stdout = _Tee(original, f)
    return original


def restore_stdout(original):
    sys.stdout = original


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def env_info() -> dict:
    """记录运行环境，写进每个结果文件，便于复现与横向比较。"""
    import platform
    import torch
    import transformers

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        info["gpu"] = prop.name
        info["gpu_mem_gb"] = round(prop.total_memory / 1024 ** 3, 1)
    return info
