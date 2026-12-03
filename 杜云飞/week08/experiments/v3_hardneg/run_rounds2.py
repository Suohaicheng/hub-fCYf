#!/usr/bin/env python
"""R2/R3 重跑（挖矿构造已修正为 anchor-specific 最近邻）。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PY = sys.executable
RUNS = HERE / "runs"
TRIP = HERE / "triplets"
LOG = HERE / "run_rounds2.log"
DATA = str(ROOT / "data" / "afqmc")
BERT = "D:/AI_learn/Model/bert-base-chinese"
R1 = RUNS / "R1-converge"


def log(m):
    line = f"[{datetime.now():%H:%M:%S}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sh(name, cmd):
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "cmd.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    log("RUN " + name)
    t0 = time.time()
    with open(out / "stdout.txt", "w", encoding="utf-8", errors="replace") as fh:
        p = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT,
                           env={**os.environ, "PYTHONIOENCODING": "utf-8",
                                "KMP_DUPLICATE_LIB_OK": "TRUE"})
    log(f"END {name} exit={p.returncode} {time.time() - t0:.0f}s")
    if p.returncode != 0:
        raise SystemExit((out / "stdout.txt").read_text(encoding="utf-8", errors="replace")[-800:])
    return out


def met(rundir, tag):
    return json.loads((Path(rundir) / "errors" / f"{tag}_metrics.json").read_text(encoding="utf-8"))


def main():
    r1 = R1 / "ckpt" / "biencoder_triplet_best.pt"
    thr1 = met(R1, "R1_val")["threshold"]
    err_csv = R1 / "errors" / "R1_train_errors.csv"

    # 三种候选池/比例
    jobs = [
        ("R2-errors", ["--pool", "errors", "--fp_ratio", "1.0", "--errors_csv", str(err_csv)]),
        ("R2-errors45", ["--pool", "errors", "--fp_ratio", "0.45", "--errors_csv", str(err_csv)]),
        ("R2-allpool", ["--pool", "all", "--fp_ratio", "1.0"]),
    ]
    for name, extra in jobs:
        sh(name + "-mine", [PY, str(HERE / "mine_hard.py"), "--data_dir", DATA, "--ckpt", str(r1),
                            "--out", str(TRIP / f"{name}.jsonl"),
                            "--mining_json", str(TRIP / f"{name}.MINING.json"),
                            "--bert_path", BERT] + extra)

    arms = [
        ("R2-errors", "R2-errors.jsonl", "0.3", "2e-5"),
        ("R2-errors45", "R2-errors45.jsonl", "0.3", "2e-5"),
        ("R2-allpool", "R2-allpool.jsonl", "0.3", "2e-5"),
        ("R2-m0.1-err", "R2-errors.jsonl", "0.1", "2e-5"),
        ("R2-lrlow-err", "R2-errors.jsonl", "0.3", "4e-6"),
    ]
    for name, trip, margin, lr in arms:
        sh(name, [PY, str(HERE / "train_iter.py"), "--data_dir", DATA, "--outdir", str(RUNS / name),
                  "--init_ckpt", str(r1), "--triplets", str(TRIP / trip),
                  "--epochs", "2", "--margin", margin, "--lr", lr, "--bert_path", BERT])
        sh(name + "-eval", [PY, str(HERE / "eval_round.py"),
                            "--ckpt", str(RUNS / name / "ckpt" / "biencoder_triplet_best.pt"),
                            "--split", "validation", "--tag", f"{name}_val",
                            "--outdir", str(RUNS / name), "--fixed_threshold", str(thr1),
                            "--do_anisotropy"])
        m = met(RUNS / name, f"{name}_val")
        log(f"{name}: acc={m['accuracy']:.4f} f1={m['f1_weighted']:.4f} auc={m['auc']:.4f} "
            f"thr={m['threshold']:.3f} margin={m['margin']:.3f}")

    # R3：从 R2-errors 再挖一轮
    r2b = RUNS / "R2-errors" / "ckpt" / "biencoder_triplet_best.pt"
    m2 = met(RUNS / "R2-errors", "R2-errors_val")
    sh("R2-errors-eval-train", [PY, str(HERE / "eval_round.py"), "--ckpt", str(r2b),
                                "--split", "train", "--tag", "R2_errors_train",
                                "--fixed_threshold", str(m2["threshold"]),
                                "--outdir", str(RUNS / "R2-errors")])
    sh("R3-errors-mine", [PY, str(HERE / "mine_hard.py"), "--data_dir", DATA, "--ckpt", str(r2b),
                          "--pool", "errors", "--fp_ratio", "1.0",
                          "--errors_csv", str(RUNS / "R2-errors" / "errors" / "R2_errors_train_errors.csv"),
                          "--out", str(TRIP / "R3-errors.jsonl"),
                          "--mining_json", str(TRIP / "R3-errors.MINING.json"),
                          "--bert_path", BERT])
    sh("R3-errors", [PY, str(HERE / "train_iter.py"), "--data_dir", DATA,
                     "--outdir", str(RUNS / "R3-errors"), "--init_ckpt", str(r2b),
                     "--triplets", str(TRIP / "R3-errors.jsonl"), "--epochs", "2",
                     "--margin", "0.3", "--lr", "2e-5", "--bert_path", BERT])
    sh("R3-errors-eval", [PY, str(HERE / "eval_round.py"),
                          "--ckpt", str(RUNS / "R3-errors" / "ckpt" / "biencoder_triplet_best.pt"),
                          "--split", "validation", "--tag", "R3-errors_val",
                          "--outdir", str(RUNS / "R3-errors"),
                          "--fixed_threshold", str(m2["threshold"]), "--do_anisotropy"])
    m3 = met(RUNS / "R3-errors", "R3-errors_val")
    log(f"R3-errors: acc={m3['accuracy']:.4f} f1={m3['f1_weighted']:.4f} auc={m3['auc']:.4f}")
    log("R2/R3 全部完成")


if __name__ == "__main__":
    main()
