"""
汇率工具：按最新或指定日期汇率换算金额（Frankfurter，无需 API Key）。

为什么不自己维护汇率表：
  汇率每天都在动，写死的表第二天就是错的。Frankfurter 直接用欧洲央行
  参考汇率，免费、无 Key，还能查历史某一天的汇率。

「查不到」与「接口坏了」在这里各有一个典型场景：
  - 货币代码不在支持列表 -> Frankfurter 返回 404 -> empty（换货币，不是系统故障）
  - 网络超时 -> timeout -> 可以重试
  两者混成一句「查询失败」，模型就会把「不支持这个币种」当成网络问题反复重试。
"""

import re
import time

from . import envelope
from .http import ToolError, get_json

TAG = "汇率"
BASE = "https://api.frankfurter.app"
SOURCE = "Frankfurter（欧洲央行参考汇率）"
_CODE_RE = re.compile(r"^[A-Z]{3}$")


def _norm_code(value) -> str:
    return str(value or "").strip().upper()


def convert_currency(amount, from_currency: str, to_currency: str, date: str = "") -> dict:
    started = time.perf_counter()

    def elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    try:
        value = float(amount)
    except (TypeError, ValueError):
        return envelope.param(
            "convert_currency", "amount", "数字金额", amount,
            '{"amount": 100, "from_currency": "CNY", "to_currency": "USD"}', elapsed(),
        )
    if value <= 0:
        return envelope.param(
            "convert_currency", "amount", "大于 0 的金额", amount,
            '{"amount": 100, "from_currency": "CNY", "to_currency": "USD"}', elapsed(),
        )

    src = _norm_code(from_currency)
    dst = _norm_code(to_currency)

    if not _CODE_RE.match(src):
        return envelope.param(
            "convert_currency", "from_currency", "3 位货币代码，如 CNY、USD", from_currency,
            '{"amount": 100, "from_currency": "CNY", "to_currency": "USD"}', elapsed(),
        )
    if not _CODE_RE.match(dst):
        return envelope.param(
            "convert_currency", "to_currency", "3 位货币代码，如 CNY、USD", to_currency,
            '{"amount": 100, "from_currency": "CNY", "to_currency": "USD"}', elapsed(),
        )
    if src == dst:
        return envelope.ok(
            TAG,
            f"{value:g} {src} = {value:g} {dst}",
            items=["源货币与目标货币相同，无需换算"],
            source="无需查询",
            data={"amount": value, "from": src, "to": dst, "rate": 1.0, "result": value},
            latency_ms=elapsed(),
        )

    day = (date or "").strip()
    if day and not re.match(r"^\d{4}-\d{2}-\d{2}$", day):
        return envelope.param(
            "convert_currency", "date", "YYYY-MM-DD 格式，或留空表示最新汇率", date,
            '{"amount": 100, "from_currency": "CNY", "to_currency": "USD", "date": "2026-11-03"}',
            elapsed(),
        )

    url = f"{BASE}/{day or 'latest'}"
    try:
        data = get_json(url, {"from": src, "to": dst, "amount": value}, timeout=10.0)
    except ToolError as e:
        if e.kind == "empty":
            return envelope.empty(
                TAG, f"{src} 到 {dst} 的汇率",
                reasons=["该货币代码不在欧洲央行参考汇率列表里", "两个币种之间没有可直接换算的中间价"],
                next_steps=[
                    "换用常见货币代码，如 USD、CNY、EUR、JPY、GBP、HKD",
                    "用 USD 作为中转：先换 USD 再换目标币",
                    "仍查不到就如实告知用户",
                ],
                latency_ms=elapsed(),
            )
        return envelope.fail(
            TAG, f"汇率接口不可用（{e.message}）。",
            next_steps=["重试一次；该接口偶发较慢", "仍失败就换用其他数据源或如实告知"],
            kind=e.kind, latency_ms=elapsed(),
        )

    rates = data.get("rates") or {}
    converted = rates.get(dst)
    if converted is None:
        return envelope.empty(
            TAG, f"{src} 到 {dst} 的汇率",
            reasons=["返回结果里没有目标货币"],
            next_steps=["确认货币代码是否正确", "改用 USD 中转"],
            latency_ms=elapsed(),
        )

    result = float(converted)
    rate = result / value if value else 0.0
    rate_date = str(data.get("date") or day or "")

    return envelope.ok(
        TAG,
        f"{value:g} {src} ≈ {result:.4f} {dst}",
        items=[
            f"汇率：1 {src} = {rate:.6g} {dst}",
            f"换算结果：{result:.4f} {dst}",
            f"汇率日期：{rate_date}",
        ],
        source=SOURCE,
        as_of=rate_date,
        note="这是欧洲央行参考汇率，不含手续费；实际结汇以银行牌价为准，回答时要说明这一点。",
        data={
            "amount": value,
            "from": src,
            "to": dst,
            "rate": rate,
            "result": result,
            "date": rate_date,
        },
        latency_ms=elapsed(),
    )
