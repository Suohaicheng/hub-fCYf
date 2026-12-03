# 全量重跑脚本（后台执行，约 40 分钟）
# 目的：把 3 个训练 + 3 个评测按验收配置重跑一遍，产出学生可复看的日志三件套。
# 说明：每个 python 进程自己会把 stdout/stderr tee 到 outputs/logs/<method>_console.log，
#       这里只在 master log 里记"第几步、开始/结束时间、退出码"，方便事后核对总耗时。

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from biencoder.train import OUTPUT_DIR

# 尽量保证中文/符号日志在 Windows 控制台也能正常输出
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
OUTPUT_DIR = ROOT / "my_task_outputs"
CKPT_DIR   = OUTPUT_DIR / "checkpoints"
LOG_DIR    = OUTPUT_DIR / "logs"

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"

log_dir = ROOT / "outputs" / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
master = log_dir / "_full_rerun_master.log"


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with open(master, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


steps = [
    # {
    #     "name": "1_biencoder_cosine",
    #     "cmd": [
    #         "biencoder/train.py", "--loss", "cosine", "--epochs", "5",
    #         "--num_hidden_layers", "12",
    #          "--batch_size", "32",
    #         "--seed", "42", "--log_every", "50",
    #     ],
    # },
    # {
    #     "name": "2_biencoder_triplet",
    #     "cmd": [
    #         "biencoder/train.py", "--loss", "triplet", "--epochs", "5",
    #         "--num_hidden_layers", "12",
    #         "--batch_size", "32",
    #         "--seed", "42", "--log_every", "50",
    #     ],
    # },
    {
        "name": "3_crossencoder",
        "cmd": [
            "crossencoder/train.py", "--epochs", "5",
            "--num_hidden_layers", "12",
            "--batch_size", "32",
            "--seed", "42", "--log_every", "50",
        ],
    },
    # {
    #     "name": "4_eval_biencoder_cosine",
    #     "cmd": [
    #         "biencoder/evaluate.py", "--ckpt",
    #         "my_task_outputs/checkpoints/biencoder_cosine_best.pt",
    #     ],
    # },
    # {
    #     "name": "5_eval_biencoder_triplet",
    #     "cmd": [
    #         "biencoder/evaluate.py", "--ckpt",
    #         "my_task_outputs/checkpoints/biencoder_triplet_best.pt",
    #     ],
    # },
    {
        "name": "6_eval_crossencoder",
        "cmd": [
            "crossencoder/evaluate.py", "--ckpt",
            "my_task_outputs/checkpoints/crossencoder_best.pt",
        ],
    },
]


def main() -> None:
    log(f"================ 全量重跑开始（共 {len(steps)} 步）================")
    failed = []

    for step in steps:
        name = step["name"]
        cmd = step["cmd"]
        start = datetime.now()
        log(f"▶ 开始 {name} : python {' '.join(cmd)}")

        completed = subprocess.run([sys.executable, *cmd], env=env, check=False)
        code = completed.returncode
        elapsed = int((datetime.now() - start).total_seconds())

        log(f"■ 结束 {name} : exit={code}  用时 {elapsed}s")
        if code != 0:
            failed.append(f"{name}(exit={code})")

    log(f"================ 全部结束；失败步骤: {', '.join(failed)} ================")


if __name__ == "__main__":
    main()
