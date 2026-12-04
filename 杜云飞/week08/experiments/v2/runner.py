#!/usr/bin/env python
"""实验执行器（交付契约 v2）—— 项目无关，靠 plan.json 驱动。

v2 = v1 的 runner.py 原样复用（同一套交付契约），只多一个 --deadline：
到点后不再启动新 run，把剩余项记成 skipped（不写 MANIFEST，--resume 时可续）。
这是为了「早上九点前必须做完」的硬截止——宁可少跑一条 P2，也不能让 P0 被一个
慢实验堵在后面跑不完。

为什么需要它
------------
训练脚本的产物路径是写死的（`outputs/checkpoints/xxx_best.pt`），连跑五组实验就会
互相覆盖：最后的 checkpoint 活着，前四组的模型和可复现状态全没了。这个执行器把
「一条实验 = 一个目录」变成硬约束，跑完再落一份可追溯的 MANIFEST。

三条硬规则
----------
1. **一条 run 一个目录**：`runs/<run_id>/` 已存在就拒绝执行（--force 才新建带序号的新目录），
   任何情况下都不复用、不覆盖旧目录。
2. **产物只进自己的目录**：统一注入 `--outdir <rundir>`，脚本不再写项目 `outputs/`。
3. **跑完必须留下档案**：`MANIFEST.json` 记录基线是谁、改了哪个变量（before→after）、
   完整命令、源码 sha（证明代码是否被改过）、产物清单（size + sha256）、指标和口径。
   缺产物即判 `missing_artifacts`，不允许「exit 0 但没有证据」。

用法
----
    python experiments/v1/runner.py --list
    python experiments/v1/runner.py --only baseline-e1
    python experiments/v1/runner.py --group layers
    python experiments/v1/runner.py --all --resume

plan.json 单条结构
------------------
{
  "run_id": "ablation-num_hidden_layers-12",
  "group": "layers",
  "dim": "num_hidden_layers",        # 唯一变量名（相对基线改了哪个）
  "before": 4,                       # 基线取值（口径说明用）
  "after": 12,                       # 本行取值
  "baseline_ref": "baseline-e1",     # 分母是哪条 run；没有就空串
  "script": "src/train_biencoder.py",
  "args": ["--loss", "cosine", "..."],
  "outdir_flag": "--outdir",         # SFT 用 --output_dir
  "primary_key": "val_acc",          # 取哪个指标当主指标（留空则自动探测）
  "expect": ["ckpt/*.pt", "*_log.json"],   # 预期产物 glob，跑完校验
  "links": {"bundle/ckpt/x.pt": "baseline-e1/ckpt/x.pt"},  # 需要多份产物同目录时用
  "note": "文档 ARCHITECTURE.md:226 的全量层数"
}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent          # experiments/v1
PROJECT_ROOT = HERE.parent.parent               # 项目根
RUNS_DIR = HERE / "runs"
SNAPSHOT = HERE / "code_snapshot.json"          # 本轮开始时的源码指纹
LEDGER = HERE / "runs.json"                     # 汇总账（回灌入口）

CHUNK = 1 << 20
HASH_LIMIT = 256 * 1024 * 1024                  # 超过 256MB 的不算 sha（ckpt 常见 180MB，仍会算）

# 任务书按 6 个阶段分组（见 runbook/retro.py 的 STAGE_META）：
# 1 地图入口 / 2 数据 / 3 模型结构 / 4 训练优化 / 5 评估 / 6 工程复现。
# 映射集中在执行器里，plan 条目只写有语义的 group 名，避免每条都手填数字填错。
STAGE_OF_GROUP = {
    "smoke": 1,
    "baseline": 4,
    "layers": 3,
    "pool": 3,
    "loss": 3,
    "margin": 4,
    "epochs": 4,
    "dataset": 4,
    "eval": 5,
    "diagnostic": 5,
    "compare": 6,
    "llm": 4,
    "sft": 4,
}


# ------------------------------------------------------------------ 基础工具
def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> tuple[str, bool]:
    """返回 (sha256, 是否完整计算)。超大文件只算前 8MB 并标记 partial，避免拖慢每一轮。"""
    h = hashlib.sha256()
    size = path.stat().st_size
    full = size <= HASH_LIMIT
    with path.open("rb") as fh:
        if full:
            while chunk := fh.read(CHUNK):
                h.update(chunk)
        else:
            h.update(fh.read(8 * CHUNK))
    return h.hexdigest() + ("" if full else f":partial:{size}"), full


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ 代码指纹
def code_state(plan: dict[str, Any]) -> dict[str, Any]:
    """记录本轮所有涉及脚本的 sha，并与快照对比。

    实验最怕的不是没跑，而是「跑到一半改了代码」——那样前后两组结果不可比。
    这里把漂移显式记下来，MANIFEST 里 `drift: true` 就是警告。
    """
    scripts = sorted({str(item.get("script") or "") for item in plan.get("runs", []) if item.get("script")})
    current = {}
    for script in scripts:
        path = PROJECT_ROOT / script
        if not path.exists():
            current[script] = {"exists": False}
            continue
        current[script] = {
            "exists": True,
            "bytes": path.stat().st_size,
            "sha256": _sha256(path)[0],
        }

    snap = None
    if SNAPSHOT.exists():
        try:
            snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            snap = None

    if snap is None:
        snap = {
            "created_at": _utc(),
            "note": "本轮实验开始时的源码指纹；之后任何脚本 sha 变化都会在 MANIFEST 里标 drift",
            "changes": [],
            "files": current,
        }
        _write_json(SNAPSHOT, snap)
        return {"drift": False, "against": "self", "files": current}

    drift = False
    changed = []
    base = snap.get("files", {})
    for script, info in current.items():
        old = base.get(script) or {}
        if old.get("sha256") != info.get("sha256"):
            drift = True
            changed.append(script)
    return {"drift": drift, "against": "code_snapshot.json", "changed": changed, "files": current}


# ------------------------------------------------------------------ 产物与指标
_KIND = (
    ("ckpt", (".pt", ".bin", ".safetensors", ".ckpt")),
    ("figure", (".png", ".jpg", ".svg")),
    ("log", (".log", ".txt", ".jsonl")),
    ("metrics", (".json",)),
)


def _kind_of(path: Path) -> str:
    suffix = path.suffix.lower()
    for kind, exts in _KIND:
        if suffix in exts:
            return kind
    return "other"


def scan_artifacts(rundir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in sorted(rundir.rglob("*")):
        if not path.is_file():
            continue
        digest, full = _sha256(path)
        out.append(
            {
                "path": _rel(path, PROJECT_ROOT),
                "kind": _kind_of(path),
                "bytes": path.stat().st_size,
                "sha256": digest,
                "hashed_fully": full,
            }
        )
    return out


def extract_metrics(rundir: Path, primary_key: str = "") -> dict[str, Any]:
    """从产物里抽指标。顺序即优先级：结构化结果 > 训练日志 > 对比汇总。

    只读文件，不做任何猜测；读不到就返回空，让 MANIFEST 显示「无指标」而不是编一个 0。
    """
    found: dict[str, Any] = {}
    epochs: list[dict[str, Any]] = []

    # 1) evaluate.py 的 metrics.json
    for path in rundir.rglob("metrics.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for key in ("accuracy", "f1", "auc", "threshold"):
            if key in data and isinstance(data[key], (int, float)):
                found[key] = data[key]
        found.setdefault("n_samples", data.get("n_samples"))
        break

    # 2) 训练日志（list[{epoch, train_loss, val_acc, val_f1, ...}]）
    for path in sorted(rundir.rglob("*_log.json")):
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(rows, list) or not rows:
            continue
        epochs = [row for row in rows if isinstance(row, dict)]
        accs = [row["val_acc"] for row in epochs if isinstance(row.get("val_acc"), (int, float))]
        f1s = [row["val_f1"] for row in epochs if isinstance(row.get("val_f1"), (int, float))]
        if accs:
            found["best_val_acc"] = max(accs)
            found["last_val_acc"] = accs[-1]
        if f1s:
            found["best_val_f1"] = max(f1s)
            found["last_val_f1"] = f1s[-1]
        if isinstance(epochs[-1].get("train_loss"), (int, float)):
            found["last_train_loss"] = epochs[-1]["train_loss"]
        found["epochs_ran"] = len(epochs)
        found["elapsed_s"] = sum(
            row["elapsed_s"] for row in epochs if isinstance(row.get("elapsed_s"), (int, float))
        ) or None
        break

    # 3) SFT 评估
    for path in rundir.rglob("sft_results.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for key in ("accuracy", "f1_weighted", "f1_pos", "parse_fail", "n_samples"):
            if isinstance(data.get(key), (int, float)):
                found[key] = data[key]
        break

    # 4) LLM 对比
    for path in rundir.rglob("llm_compare_results.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        metrics = data.get("metrics") or {}
        if isinstance(metrics, dict):
            for key in ("accuracy", "f1_pos", "precision_pos", "recall_pos", "n_fail"):
                if isinstance(metrics.get(key), (int, float)):
                    found[key] = metrics[key]
        found["model"] = data.get("model")
        found["n_samples"] = data.get("n_samples")
        break

    # 5) 多方法对比
    for path in rundir.rglob("method_comparison.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        rows = data.get("methods") if isinstance(data, dict) else None
        if isinstance(rows, list):
            found["methods"] = [
                {
                    "key": row.get("key"),
                    "accuracy": row.get("accuracy"),
                    "f1": row.get("f1"),
                }
                for row in rows
                if isinstance(row, dict)
            ]
        break

    # 主指标：plan 指定 > 常见命名
    order = [primary_key] if primary_key else []
    order += ["accuracy", "best_val_acc", "val_acc", "f1_weighted", "f1", "f1_pos"]
    primary = {"key": "", "value": None}
    for key in order:
        if key and isinstance(found.get(key), (int, float)):
            primary = {"key": key, "value": found[key]}
            break

    return {"primary": primary, "values": found, "epochs": epochs}


# ------------------------------------------------------------------ 单条执行
def _prepare_links(item: dict[str, Any], rundir: Path) -> list[str]:
    """把别的 run 的产物链进本 run（例如 compare_methods 需要 3 个 ckpt 同目录）。

    优先硬链接（不占空间、同盘可用），失败退回复制。
    """
    created: list[str] = []
    for target_rel, source_rel in (item.get("links") or {}).items():
        target = rundir / target_rel
        source = RUNS_DIR / source_rel
        if not source.exists():
            raise FileNotFoundError(f"要链接的产物不存在：{source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            continue
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
        created.append(target_rel)
    return created


def _check_expect(item: dict[str, Any], rundir: Path) -> list[str]:
    missing = []
    for pattern in item.get("expect") or []:
        if not list(rundir.glob(pattern)):
            missing.append(pattern)
    return missing


def run_one(item: dict[str, Any], plan: dict[str, Any], *, force: bool = False, timeout: int = 7200) -> dict[str, Any]:
    run_id = str(item["run_id"])
    rundir = RUNS_DIR / run_id

    # 硬规则 1：已存在的目录绝不复用
    if rundir.exists() and any(rundir.iterdir()):
        if not force:
            raise SystemExit(
                f"[refuse] {run_id} 已有产物，拒绝覆盖。\n"
                f"         要重跑请先删 {_rel(rundir, PROJECT_ROOT)}，或加 --force 生成新目录。"
            )
        suffix = 2
        while (RUNS_DIR / f"{run_id}-{suffix}").exists():
            suffix += 1
        run_id = f"{run_id}-{suffix}"
        rundir = RUNS_DIR / run_id
    rundir.mkdir(parents=True, exist_ok=True)

    outdir_flag = str(item.get("outdir_flag") or "--outdir")
    # `{run_dir}` 占位符让计划能引用「本 run 自己的目录」（如 compare_methods 的 --ckpt_dir），
    # 否则 plan.json 里就得写死路径，换个项目/换台机器就失效。
    resolved = [str(a).replace("{run_dir}", str(rundir)) for a in item.get("args") or []]
    cmd = [sys.executable, str(item["script"]), *resolved]
    if outdir_flag:
        cmd += [outdir_flag, str(rundir)]

    (rundir / "cmd.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    links = _prepare_links(item, rundir)

    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "KMP_DUPLICATE_LIB_OK": "TRUE",
        "CODELAB_RUN_ID": run_id,
    }
    started = time.time()
    print(f"\n=== {run_id} ===")
    print("  cmd:", " ".join(cmd))
    with (rundir / "stdout.txt").open("w", encoding="utf-8", errors="replace") as fh:
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=fh,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=timeout,
            )
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            fh.write(f"\n[timeout] 超过 {timeout}s 被终止\n")
            exit_code = -9

    elapsed = round(time.time() - started, 1)
    artifacts = scan_artifacts(rundir)
    missing = _check_expect(item, rundir) if exit_code == 0 else []
    metrics = extract_metrics(rundir, str(item.get("primary_key") or ""))
    state = code_state(plan)
    tail = (rundir / "stdout.txt").read_text(encoding="utf-8", errors="replace")[-600:]

    status = "ok"
    if exit_code != 0:
        status = "failed"
    elif missing:
        status = "missing_artifacts"

    manifest = {
        "run_id": run_id,
        "status": status,
        "baseline_ref": str(item.get("baseline_ref") or ""),
        "group": str(item.get("group") or ""),
        "dim": str(item.get("dim") or ""),
        "before": item.get("before"),
        "after": item.get("after"),
        "note": str(item.get("note") or ""),
        "cmd": " ".join(cmd),
        "script": str(item["script"]),
        "args": [str(a) for a in item.get("args") or []],
        "outdir": _rel(rundir, PROJECT_ROOT),
        "exit_code": exit_code,
        "elapsed_s": elapsed,
        "started_at": _utc(),
        "metrics": metrics["primary"],
        "metrics_all": metrics["values"],
        "epochs": metrics["epochs"],
        "artifacts": artifacts,
        "missing_artifacts": missing,
        "code_state": state,
        "links": links,
        "caliber": plan.get("caliber") or {},
        "stdout_tail": tail,
    }
    _write_json(rundir / "MANIFEST.json", manifest)

    flag = {"ok": "OK", "failed": "FAILED", "missing_artifacts": "PARTIAL"}[status]
    print(f"  [{flag}] exit={exit_code} {elapsed}s artifacts={len(artifacts)} primary={metrics['primary']}")
    if missing:
        print(f"  缺产物: {missing}")
    if state.get("drift"):
        print(f"  [warn] 源码与快照不一致: {state.get('changed')}")
    return manifest


# ------------------------------------------------------------------ 汇总
def write_ledger() -> dict[str, Any]:
    """把所有 MANIFEST 收成 runs.json：字段兼容 CodeLab 的 /runs/ingest，另带档案字段。"""
    runs: list[dict[str, Any]] = []
    for manifest_path in sorted(RUNS_DIR.glob("*/MANIFEST.json")):
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        values = m.get("metrics_all") or {}
        runs.append(
            {
                # --- CodeLab 契约字段 ---
                "id": m["run_id"],
                "stage": STAGE_OF_GROUP.get(str(m.get("group") or ""), 4),
                "grp": m.get("group") or m.get("dim") or "",
                "cmd": m.get("cmd") or "",
                "outdir": m.get("outdir") or "",
                "note": m.get("note") or "",
                "exit_code": m.get("exit_code"),
                "elapsed_s": m.get("elapsed_s"),
                "epochs": m.get("epochs") or [],
                "best_val_acc": values.get("best_val_acc") or values.get("accuracy"),
                "log_path": next(
                    (a["path"] for a in (m.get("artifacts") or []) if a["kind"] == "metrics" and a["path"].endswith("_log.json")),
                    "",
                ),
                # --- 档案扩展字段（v17）---
                "baseline_ref": m.get("baseline_ref") or "",
                "dim": m.get("dim") or "",
                "before": m.get("before"),
                "after": m.get("after"),
                "metrics": values,
                "artifacts": m.get("artifacts") or [],
                "code_state": {
                    "drift": bool((m.get("code_state") or {}).get("drift")),
                    "files": (m.get("code_state") or {}).get("files") or {},
                },
                "caliber": m.get("caliber") or {},
                "status": m.get("status") or "",
            }
        )
    payload = {
        "generated_at": _utc(),
        "project_root": str(PROJECT_ROOT),
        "total": len(runs),
        "ok": sum(1 for r in runs if r["status"] == "ok"),
        "runs": runs,
    }
    _write_json(LEDGER, payload)
    return payload


def _parse_deadline(text: str) -> float:
    """把 HH:MM 解析成今天的 epoch 秒；空字符串返回 0（不限）。"""
    if not text:
        return 0.0
    hh, mm = text.split(":")
    now = datetime.now()
    target = now.replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)
    return target.timestamp()


# ------------------------------------------------------------------ 入口
def main() -> int:
    parser = argparse.ArgumentParser(description="实验执行器（一条 run 一个目录，跑完出 MANIFEST）")
    parser.add_argument("--plan", default=str(HERE / "plan.json"))
    parser.add_argument("--only", action="append", default=[], help="只跑指定 run_id（可多次）")
    parser.add_argument("--group", default="", help="只跑某个分组")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--list", action="store_true", help="只列出计划，不执行")
    parser.add_argument("--resume", action="store_true", help="跳过已成功（status=ok）的 run")
    parser.add_argument("--force", action="store_true", help="旧目录已存在时新建带序号的新目录")
    parser.add_argument("--timeout", type=int, default=7200, help="单条超时秒数")
    parser.add_argument("--dry-run", action="store_true", help="打印命令但不执行")
    parser.add_argument("--deadline", default="", type=str,
                        help="HH:MM 本地时间；到点后不再启动新 run（剩余项记为 skipped）")
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    items = list(plan.get("runs") or [])
    if args.only:
        items = [item for item in items if item["run_id"] in set(args.only)]
    elif args.group:
        items = [item for item in items if item.get("group") == args.group]
    elif not args.all:
        print("要么 --all，要么 --only <id> / --group <g>；--list 可看清单")
        items = []

    if args.list or not items:
        for item in plan.get("runs") or []:
            print(f"{item['run_id']:42s} [{item.get('group',''):10s}] {item.get('note','')[:50]}")
        if not items:
            return 0

    # 先确认脚本都在，避免跑到一半才发现路径错
    for item in items:
        if not (PROJECT_ROOT / item["script"]).exists():
            print(f"[error] 脚本不存在：{item['script']}")
            return 2

    code_state(plan)  # 首次调用会写 code_snapshot.json

    if args.resume:
        kept = []
        for item in items:
            manifest = RUNS_DIR / item["run_id"] / "MANIFEST.json"
            done = False
            if manifest.exists():
                try:
                    done = json.loads(manifest.read_text(encoding="utf-8")).get("status") == "ok"
                except json.JSONDecodeError:
                    done = False
            if done:
                print(f"[skip] {item['run_id']} 已完成")
            else:
                kept.append(item)
        items = kept

    if args.dry_run:
        for item in items:
            print(" ".join([sys.executable, item["script"], *map(str, item.get("args") or []),
                            str(item.get("outdir_flag") or "--outdir"), str(RUNS_DIR / item["run_id"])]))
        return 0

    deadline = _parse_deadline(args.deadline)
    results = []
    skipped = []
    for index, item in enumerate(items, start=1):
        if deadline and time.time() > deadline:
            skipped.extend(x["run_id"] for x in items[index - 1:])
            print(f"\n[deadline] 已到截止时间，跳过 {len(skipped)} 条：{'、'.join(skipped)}")
            break
        print(f"\n[{index}/{len(items)}] {item['run_id']}")
        try:
            results.append(run_one(item, plan, force=args.force,
                                   timeout=int(item.get("timeout") or args.timeout)))
        except SystemExit as exc:
            print(exc)
            break

    if skipped:
        (HERE / "skipped.json").write_text(
            json.dumps({"skipped": skipped, "at": _utc()}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    ledger = write_ledger()
    print(f"\n汇总：{ledger['ok']}/{ledger['total']} 成功 → {_rel(LEDGER, PROJECT_ROOT)}")
    bad = [r["run_id"] for r in results if r["status"] != "ok"]
    if bad:
        print("需要处理的：" + "、".join(bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
