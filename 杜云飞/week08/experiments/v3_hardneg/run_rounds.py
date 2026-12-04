#!/usr/bin/env python
"""v3 编排器：R1 收敛 -> 挖错例 -> R2 五个臂 -> R3 再挖再训 -> 分析。

一条命令跑完，每步都落 cmd.txt + 日志，便于事后核对（不是"再跑几个模型"）。
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PY = sys.executable
RUNS = HERE / "runs"
LOG = HERE / "run_all.log"
DATA = str(ROOT / "data" / "afqmc")
BERT = "D:/AI_learn/Model/bert-base-chinese"


def log(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sh(name, cmd, outdir=None):
    """跑一条命令，stdout 落到 runs/<name>/stdout.txt，cmd 落到 cmd.txt。"""
    outdir = Path(outdir or (RUNS / name))
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "cmd.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    log("RUN " + " ".join(cmd))
    t0 = time.time()
    with open(outdir / "stdout.txt", "w", encoding="utf-8", errors="replace") as fh:
        p = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT,
                           env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8",
                                "KMP_DUPLICATE_LIB_OK": "TRUE"})
    log(f"END {name} exit={p.returncode} {time.time() - t0:.0f}s")
    if p.returncode != 0:
        tail = (outdir / "stdout.txt").read_text(encoding="utf-8", errors="replace")[-800:]
        log("FAILED TAIL:\n" + tail)
        raise SystemExit(f"{name} failed")
    return outdir


def metrics(rundir, tag):
    p = Path(rundir) / "errors" / f"{tag}_metrics.json"
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-at", type=int, default=1, choices=[1, 2],
                    help="1=从 R1 开始；2=复用已有的 R1 ckpt/指标，只重跑挖矿与 R2/R3")
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)

    if args.start_at >= 2:
        log("=== 复用 R1 产物，从 R2 开始（挖矿逻辑已修正）===")
        r1 = RUNS / "R1-converge"
        r1_best = r1 / "ckpt" / "biencoder_triplet_best.pt"
        m1 = metrics(r1, "R1_val")
        thr1 = m1["threshold"]
        log(f"R1 val: acc={m1['accuracy']:.4f} f1={m1['f1_weighted']:.4f} auc={m1['auc']:.4f} thr={thr1:.3f}")
        return run_r2_r3(r1, r1_best, thr1)

    log("=== R1: triplet 随机负例，最多 8 epoch，val AUC 连续 2 轮不升则早停 ===")
    r1 = sh("R1-converge", [PY, str(HERE / "train_iter.py"),
                            "--data_dir", DATA, "--outdir", str(RUNS / "R1-converge"),
                            "--epochs", "8", "--min_epochs", "4", "--max_epochs_no_improve", "2",
                            "--margin", "0.3", "--lr", "2e-5", "--bert_path", BERT])
    r1_best = r1 / "ckpt" / "biencoder_triplet_best.pt"

    sh("R1-eval-val", [PY, str(HERE / "eval_round.py"), "--ckpt", str(r1_best),
                       "--split", "validation", "--tag", "R1_val",
                       "--outdir", str(RUNS / "R1-converge"), "--do_anisotropy"])
    m1 = metrics(r1, "R1_val")
    thr1 = m1["threshold"]
    log(f"R1 val: acc={m1['accuracy']:.4f} f1={m1['f1_weighted']:.4f} auc={m1['auc']:.4f} thr={thr1:.3f}")

    sh("R1-eval-train", [PY, str(HERE / "eval_round.py"), "--ckpt", str(r1_best),
                         "--split", "train", "--tag", "R1_train",
                         "--fixed_threshold", str(thr1), "--outdir", str(RUNS / "R1-converge")])
    m1tr = metrics(r1, "R1_train")
    log(f"R1 train: acc={m1tr['accuracy']:.4f} fp={m1tr['n_fp']} fn={m1tr['n_fn']}")
    return run_r2_r3(r1, r1_best, thr1)


def run_r2_r3(r1, r1_best, thr1):
    # ---- 挖矿：两条构造
    for mode, name in (("replace_all", "R2-triplets-replace"), ("mixed", "R2-triplets-mixed")):
        sh(name, [PY, str(HERE / "build_triplets.py"), "--data_dir", DATA,
                  "--errors_csv", str(r1 / "errors" / "R1_train_errors.csv"),
                  "--ckpt", str(r1_best), "--threshold", str(thr1), "--mode", mode,
                  "--out", str(HERE / "triplets" / f"{name}.jsonl"),
                  "--mining_json", str(HERE / "triplets" / f"{name}.MINING.json")])

    arms = [
        ("R2-replace", "R2-triplets-replace.jsonl", "0.3", "2e-5"),
        ("R2-mixed", "R2-triplets-mixed.jsonl", "0.3", "2e-5"),
        ("R2-ctrl-random", "", "0.3", "2e-5"),
        ("R2-margin01", "R2-triplets-replace.jsonl", "0.1", "2e-5"),
        ("R2-lrlow", "R2-triplets-replace.jsonl", "0.3", "4e-6"),
    ]
    for name, trip, margin, lr in arms:
        cmd = [PY, str(HERE / "train_iter.py"), "--data_dir", DATA,
               "--outdir", str(RUNS / name), "--init_ckpt", str(r1_best),
               "--epochs", "2", "--margin", margin, "--lr", lr, "--bert_path", BERT]
        if trip:
            cmd += ["--triplets", str(HERE / "triplets" / trip)]
        sh(name, cmd)
        best = RUNS / name / "ckpt" / "biencoder_triplet_best.pt"
        sh(f"{name}-eval", [PY, str(HERE / "eval_round.py"), "--ckpt", str(best),
                            "--split", "validation", "--tag", f"{name}_val",
                            "--outdir", str(RUNS / name), "--fixed_threshold", str(thr1),
                            "--do_anisotropy"])
        mm = metrics(RUNS / name, f"{name}_val")
        log(f"{name}: acc={mm['accuracy']:.4f} f1={mm['f1_weighted']:.4f} auc={mm['auc']:.4f} "
            f"thr={mm['threshold']:.3f} margin={mm['margin']:.3f}")

    # ---- R3：从 R2-replace（复现失败的那条）再挖一轮
    log("=== R3: 从 R2-replace 再挖错例、再训 2 epoch ===")
    r2b = RUNS / "R2-replace" / "ckpt" / "biencoder_triplet_best.pt"
    m2 = metrics(RUNS / "R2-replace", "R2-replace_val")
    sh("R2-replace-eval-train", [PY, str(HERE / "eval_round.py"), "--ckpt", str(r2b),
                                 "--split", "train", "--tag", "R2_replace_train",
                                 "--fixed_threshold", str(m2["threshold"]),
                                 "--outdir", str(RUNS / "R2-replace")])
    sh("R3-triplets", [PY, str(HERE / "build_triplets.py"), "--data_dir", DATA,
                       "--errors_csv", str(RUNS / "R2-replace" / "errors" / "R2_replace_train_errors.csv"),
                       "--ckpt", str(r2b), "--threshold", str(m2["threshold"]),
                       "--mode", "replace_all",
                       "--out", str(HERE / "triplets" / "R3-triplets-replace.jsonl"),
                       "--mining_json", str(HERE / "triplets" / "R3-triplets-replace.MINING.json")])
    sh("R3-replace", [PY, str(HERE / "train_iter.py"), "--data_dir", DATA,
                      "--outdir", str(RUNS / "R3-replace"), "--init_ckpt", str(r2b),
                      "--triplets", str(HERE / "triplets" / "R3-triplets-replace.jsonl"),
                      "--epochs", "2", "--margin", "0.3", "--lr", "2e-5", "--bert_path", BERT])
    sh("R3-eval", [PY, str(HERE / "eval_round.py"),
                   "--ckpt", str(RUNS / "R3-replace" / "ckpt" / "biencoder_triplet_best.pt"),
                   "--split", "validation", "--tag", "R3_val",
                   "--outdir", str(RUNS / "R3-replace"), "--fixed_threshold", str(m2["threshold"]),
                   "--do_anisotropy"])

    log("=== 分析 ===")
    sh("analyze", [PY, str(HERE / "analyze_rounds.py")])
    log("全部完成")


if __name__ == "__main__":
    main()
