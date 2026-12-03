# -*- coding: utf-8 -*-
"""实验矩阵编排：按 config.matrix 依次跑，已完成的自动跳过（断点续跑）。

用法：
  python experiments/run_matrix.py                # 全矩阵
  python experiments/run_matrix.py --only lcqmc  # 只跑某数据集
  python experiments/run_matrix.py --dry-run     # 只打印将要执行的命令
"""

import argparse
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common.utils import ensure_dir, load_config, resolve, restore_stdout, stamp, tee_stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="只跑指定数据集（lcqmc / bq）")
    ap.add_argument("--arch", default=None, help="只跑指定范式")
    ap.add_argument("--model", default=None, help="只跑指定基模")
    ap.add_argument("--force", action="store_true", help="已存在结果也重跑")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    m = cfg["matrix"]
    jobs = [
        (ds, arch, model)
        for ds in m["datasets"] for model in m["models"] for arch in m["archs"]
    ]
    if args.only:
        jobs = [j for j in jobs if j[0] == args.only]
    if args.arch:
        jobs = [j for j in jobs if j[1] == args.arch]
    if args.model:
        jobs = [j for j in jobs if j[2] == args.model]

    results_dir = ensure_dir(resolve(cfg["paths"]["results"]))
    log_path = ensure_dir(resolve(cfg["paths"]["logs"])) / "matrix.log"
    original = tee_stdout(log_path)

    done, skipped, failed = [], [], []
    try:
        print("=" * 78)
        print(f"实验矩阵：{len(jobs)} 个任务   [{stamp()}]")
        print("=" * 78)
        t_all = time.time()

        for i, (ds, arch, model) in enumerate(jobs, 1):
            run_id = f"{ds}__{arch}__{model}"
            target = results_dir / f"{run_id}.json"
            if target.exists() and not args.force:
                print(f"[{i}/{len(jobs)}] 跳过 {run_id}（已存在）")
                skipped.append(run_id)
                continue

            cmd = [sys.executable, "train.py", "--dataset", ds, "--arch", arch, "--model", model]
            print(f"\n[{i}/{len(jobs)}] ▶ {run_id}   [{stamp()}]")
            print("  " + " ".join(cmd))
            if args.dry_run:
                continue

            t0 = time.time()
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            proc = subprocess.run(cmd, cwd=ROOT, env=env)
            cost = round(time.time() - t0, 1)
            if proc.returncode == 0:
                print(f"  ■ 完成，用时 {cost}s")
                done.append((run_id, cost))
            else:
                print(f"  ✗ 失败，退出码 {proc.returncode}，用时 {cost}s")
                failed.append((run_id, proc.returncode))

        total = round(time.time() - t_all, 1)
        print("\n" + "=" * 78)
        print(f"结束：完成 {len(done)} / 跳过 {len(skipped)} / 失败 {len(failed)}，总耗时 {total}s")
        for rid, c in done:
            print(f"  ✓ {rid}  {c}s")
        for rid, code in failed:
            print(f"  ✗ {rid}  exit={code}")
        print("=" * 78)
        return 1 if failed else 0
    finally:
        restore_stdout(original)


if __name__ == "__main__":
    sys.exit(main())
