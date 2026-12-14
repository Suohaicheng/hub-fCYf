"""E3 · 上下文不是仓库，是工位：用不完的纸不要摊在桌上。

这一段不需要调模型，直接量「一条工具消息占了多少上下文」：
  同样的数据，limit 不同，进窗口的长度就差一个量级；
  而且这件事必须在**工具侧**解决 —— 等它进了上下文再压缩，已经付过钱了。
"""
from __future__ import annotations

from fitagent import tools

RANGE = {"start_date": "2026-09-01", "end_date": "2026-12-09"}


def _tokens(text: str) -> int:
    """粗估 token：中文约 1 字 1 token，英文/数字约 4 字符 1 token。取保守估计。"""
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return int(cjk + other / 3.5)


def run() -> None:
    print("同一段 100 天数据，不同 limit 下的工具消息开销：\n")
    print(f"{'limit':<8}{'条数':<8}{'字符数':<10}{'≈tokens':<10}{'是否交代总数':<12}")
    print("-" * 52)

    baseline_rows = []
    for lim in (5, 7, 15, 31):
        res = tools.dispatch("list_daily_records", {**RANGE, "limit": lim})
        text = res["content"]
        rows = len([ln for ln in text.splitlines() if ln[:4].isdigit()])
        told = "是" if "共" in text and "仅显示前" in text else "否"
        baseline_rows.append((lim, rows, len(text), _tokens(text), told))
        print(f"{lim:<8}{rows:<8}{len(text):<10}{_tokens(text):<10}{told:<12}")

    full = tools.dispatch("list_daily_records", {**RANGE, "limit": 31})["content"]
    total_rows = tools.daily_len = len(tools.store.daily_all())
    print(f"{'（无限）':<8}{total_rows:<8}{'-':<10}{'-':<10}{'不交代':<12}"
          f"   ← 若全量返回，约 {_tokens(full) * total_rows // 31} tokens")

    print("\n另外两类长列表：")
    food = tools.dispatch("search_food_calorie", {"keyword": "鸡", "limit": 20})["content"]
    wk = tools.dispatch("list_workouts", {"start_date": "2026-09-01",
                                          "end_date": "2026-12-09", "limit": 30})["content"]
    print(f"  食物检索 limit=20：{len(food)} 字符 ≈ {_tokens(food)} tokens")
    print(f"  运动记录 limit=30：{len(wk)} 字符 ≈ {_tokens(wk)} tokens")

    print("\n截断提示长什么样（模型能据此知道「这不是全部」）：")
    tail = [ln for ln in full.splitlines() if "仅显示前" in ln]
    print("  " + (tail[0] if tail else "（无）"))

    print("\n结论：默认 limit 小、摘要优先、截断时交代总数 ——")
    print("      这三件事都在工具侧做，成本几乎为零；进了上下文再压缩，已经付过钱了。")
