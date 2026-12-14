"""
待办工具：本地待办清单（增 / 查 / 完成 / 删除 / 清空）。

为什么放一个有状态的工具进来：
  前五个工具都是「只读一次就结束」，模型很容易误以为工具调用都是无副作用的。
  待办不一样——add 会改磁盘，done 需要上一次 add 返回的编号。
  它把两类典型问题摆到台面上：
    1. 工具会改变世界，失败不能靠重试乱补（重复 add 就是两条一样的待办）；
    2. 多步任务里，后一步的参数来自前一步的返回（编号）。
  这两点在「只查数据的 Agent」里是看不到的。

存储：默认 work/.data/todos.json，可用环境变量 TODOS_FILE 覆盖（测试用）。
写入用「临时文件 + 原子替换」，避免中途崩掉留下半个 JSON。
"""

import json
import os
import time
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from . import envelope
from .messages import truncate_list

TAG = "待办"
ACTIONS = ("add", "list", "done", "remove", "clear")
MAX_TEXT = 200
MAX_ITEMS = 200

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / ".data" / "todos.json"


def _store_path() -> Path:
    override = (os.getenv("TODOS_FILE") or "").strip()
    return Path(override) if override else _DEFAULT_PATH


def _load() -> dict:
    path = _store_path()
    if not path.exists():
        return {"next_id": 1, "items": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            raise ValueError("结构不符")
        payload.setdefault("next_id", 1)
        return payload
    except (OSError, ValueError, json.JSONDecodeError):
        # 文件坏了不静默清空：先留一份备份，再从空清单继续，用户还能捞回来
        try:
            path.replace(path.with_suffix(".json.bak"))
        except OSError:
            pass
        return {"next_id": 1, "items": []}


def _save(payload: dict) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _line(item: dict) -> str:
    mark = "[x]" if item.get("done") else "[ ]"
    text = item.get("text", "")
    due = item.get("due")
    due_text = f"（截止 {due}）" if due else ""
    return f"{mark} #{item.get('id')} {text}{due_text}"


def _summary(items: list) -> str:
    total = len(items)
    pending = sum(1 for i in items if not i.get("done"))
    return f"共 {total} 条待办，其中 {pending} 条未完成"


def _bad_date(text: str) -> bool:
    try:
        datetime.strptime(text, "%Y-%m-%d")
        return False
    except ValueError:
        return True


def manage_todos(
    action: str,
    text: str = "",
    todo_id: Optional[int] = None,
    status: str = "all",
    due: str = "",
    confirm: bool = False,
    limit: int = 20,
) -> dict:
    started = time.perf_counter()

    def elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    act = str(action or "").strip().lower()
    if act not in ACTIONS:
        return envelope.param(
            "manage_todos", "action", " / ".join(ACTIONS), action,
            '{"action": "add", "text": "买牛奶"}', elapsed(),
        )

    payload = _load()
    items = payload["items"]

    # ---------------------------------------------------------------- add
    if act == "add":
        content_text = str(text or "").strip()
        if not content_text:
            return envelope.param(
                "manage_todos", "text", "非空的待办内容", text,
                '{"action": "add", "text": "买牛奶"}', elapsed(),
            )
        if len(content_text) > MAX_TEXT:
            return envelope.param(
                "manage_todos", "text", f"不超过 {MAX_TEXT} 个字符", len(content_text),
                '{"action": "add", "text": "买牛奶"}', elapsed(),
            )
        if len(items) >= MAX_ITEMS:
            return envelope.fail(
                TAG, f"清单已经到上限（{MAX_ITEMS} 条），不再新增。",
                next_steps=["先清理已完成或过期的条目", "把暂时不做的条目归档到别处"],
                latency_ms=elapsed(),
            )
        due_text = str(due or "").strip()
        if due_text and _bad_date(due_text):
            return envelope.param(
                "manage_todos", "due", "YYYY-MM-DD 格式的日期，或留空", due,
                '{"action": "add", "text": "买牛奶", "due": "2026-12-12"}', elapsed(),
            )

        new_id = int(payload.get("next_id") or 1)
        item = {
            "id": new_id,
            "text": content_text,
            "due": due_text or None,
            "done": False,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "done_at": None,
        }
        items.append(item)
        payload["next_id"] = new_id + 1
        _save(payload)

        note = _summary(items) + "。"
        if due_text and due_text < date.today().isoformat():
            note += "注意：截止日期已经过去了。"
        return envelope.ok(
            TAG, f"已添加 #{new_id}：{content_text}",
            items=[f"编号 #{new_id}", f"截止 {due_text}" if due_text else "未设截止日期"],
            note=note,
            data={"item": item, "total": len(items)},
            latency_ms=elapsed(),
        )

    # ---------------------------------------------------------------- list
    if act == "list":
        want = str(status or "all").strip().lower()
        if want not in ("all", "open", "done"):
            return envelope.param(
                "manage_todos", "status", "all（全部）/ open（未完成）/ done（已完成）", status,
                '{"action": "list", "status": "open"}', elapsed(),
            )

        rows = items
        if want == "open":
            rows = [i for i in items if not i.get("done")]
        elif want == "done":
            rows = [i for i in items if i.get("done")]

        if not rows:
            label = {"all": "待办", "open": "未完成的待办", "done": "已完成的待办"}[want]
            return envelope.empty(
                TAG, f"{label}记录",
                reasons=["清单是空的", "该筛选条件下确实没有条目"],
                next_steps=[
                    "先用 add 添加一条待办",
                    "或把 status 改成 all 查看全部",
                    "确认用户是否想查别的东西",
                ],
                data={"total": 0, "filter": want},
                latency_ms=elapsed(),
            )

        try:
            shown, cut = truncate_list(rows, int(limit))
        except (TypeError, ValueError):
            shown, cut = rows, ""

        lines = [_line(i) for i in shown]
        if cut:
            lines.append(cut)

        return envelope.ok(
            TAG, _summary(items),
            lines=lines,
            source="本地待办清单",
            as_of=datetime.now().strftime("%Y-%m-%d %H:%M"),
            data={"total": len(items), "returned": len(shown), "filter": want,
                  "items": shown},
            latency_ms=elapsed(),
        )

    # ---------------------------------------------------------------- done / remove
    if act in ("done", "remove"):
        try:
            target = int(todo_id) if todo_id is not None else None
        except (TypeError, ValueError):
            target = None
        if target is None:
            return envelope.param(
                "manage_todos", "todo_id", "整数编号，来自 list 返回的 #编号", todo_id,
                '{"action": "done", "todo_id": 3}', elapsed(),
            )

        hit = next((i for i in items if int(i.get("id", -1)) == target), None)
        if hit is None:
            ids = "、".join(f"#{i.get('id')}" for i in items[:10]) or "（当前没有待办）"
            return envelope.empty(
                TAG, f"编号 #{target} 的待办",
                reasons=["编号不存在", "该条目可能已经被删除"],
                next_steps=[f"先用 list 查看现有编号：{ids}", "确认编号后再操作"],
                data={"todo_id": target},
                latency_ms=elapsed(),
            )

        if act == "done":
            if hit.get("done"):
                return envelope.ok(
                    TAG, f"#{target} 已经是完成状态，没有改动",
                    lines=[_line(hit)], note=_summary(items) + "。",
                    data={"item": hit, "total": len(items)}, latency_ms=elapsed(),
                )
            hit["done"] = True
            hit["done_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            _save(payload)
            return envelope.ok(
                TAG, f"已完成 #{target}：{hit.get('text')}",
                lines=[_line(hit)], note=_summary(items) + "。",
                data={"item": hit, "total": len(items)}, latency_ms=elapsed(),
            )

        items.remove(hit)
        _save(payload)
        return envelope.ok(
            TAG, f"已删除 #{target}：{hit.get('text')}",
            note=_summary(items) + "。这是一次删除操作，原内容不再保留。",
            data={"removed": hit, "total": len(items)}, latency_ms=elapsed(),
        )

    # ---------------------------------------------------------------- clear
    if not confirm:
        return envelope.param(
            "manage_todos", "confirm",
            "布尔值 true（删除是有副作用的操作，必须显式确认）", confirm,
            '{"action": "clear", "confirm": true}', elapsed(),
        )
    removed = len(items)
    payload["items"] = []
    payload["next_id"] = 1
    _save(payload)
    return envelope.ok(
        TAG, f"已清空 {removed} 条待办",
        note="清单编号从 #1 重新开始。",
        data={"removed": removed, "total": 0},
        latency_ms=elapsed(),
    )
