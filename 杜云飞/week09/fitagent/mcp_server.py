"""MCP server：把六个工具声明一次，所有客户端都能用。

MCP 解决的不是「更快」，是**集成爆炸**：
  没有协议：3 个客户端 × 4 个工具 = 12 条适配；
  有了协议：3 + 4 = 7 条，各自只连协议一次，加一个客户端 +1、加一个工具 +1。

两个在真实实现里一定会踩到的坑，这里都处理了：
  坑 1 · 失败态在协议里会丢：MCP 的返回只有 content 文本，没有 ok / error_type。
         若只返回原文，Agent 会把「查不到」当成「查到了但没内容」。
         修法：把 {ok, error_type, content} 序列化成 JSON 再发。
  坑 2 · 子进程收不到父进程的环境：stdio_client 默认只传一个「安全子集」，
         FIT_FAIL_INJECT 之类不在里面，评测的 L3 会静默失效。
         修法：客户端显式传 env=dict(os.environ)（见 providers.mcp_session）。

单独启动（可选，用于 MCP Inspector 检查）：
    python -m fitagent.mcp_server
"""
from __future__ import annotations

import json

from mcp.server.fastmcp import FastMCP

from . import tools

mcp = FastMCP("fitagent")


def _wrap(name: str, args: dict) -> str:
    """把结构化的 dispatch 结果编码成 JSON 文本 —— 这是「失败态不丢」的关键一行。"""
    res = tools.dispatch(name, args)
    return json.dumps({
        "ok": res.get("ok"),
        "error_type": res.get("error_type"),
        "content": res.get("content", ""),
    }, ensure_ascii=False)


@mcp.tool()
def get_daily_record(date: str) -> str:
    """查询某一天的体征快照（体重、体脂率、睡眠、静息心率、步数）。

    date 必须是 YYYY-MM-DD。只用于「某一天」的问题；区间、趋势、平均值请用 list_daily_records。
    """
    return _wrap("get_daily_record", {"date": date})


@mcp.tool()
def list_daily_records(start_date: str, end_date: str, limit: int | None = None) -> str:
    """查询一段时间内的体征记录列表（按日期倒序），用于趋势/平均/变化量。

    start_date、end_date 均为 YYYY-MM-DD（含当天）；limit 默认 7、最多 31。
    """
    args = {"start_date": start_date, "end_date": end_date}
    if limit is not None:
        args["limit"] = limit
    return _wrap("list_daily_records", args)


@mcp.tool()
def list_workouts(start_date: str, end_date: str, limit: int | None = None) -> str:
    """查询一段时间内的运动记录（项目、时长、消耗千卡、平均心率）与区间合计。

    start_date、end_date 均为 YYYY-MM-DD；limit 默认 10、最多 30。
    """
    args = {"start_date": start_date, "end_date": end_date}
    if limit is not None:
        args["limit"] = limit
    return _wrap("list_workouts", args)


@mcp.tool()
def calc_stats(start_date: str, end_date: str, metric: str = "weight_kg",
               operation: str = "mean") -> str:
    """对一段区间的体征数据做汇总计算（mean/sum/min/max/delta）。

    metric 取 weight_kg、body_fat_pct、sleep_hours、resting_hr、steps 之一；
    operation 取 mean、sum、min、max、delta 之一。日期格式 YYYY-MM-DD。
    """
    return _wrap("calc_stats", {"start_date": start_date, "end_date": end_date,
                                "metric": metric, "operation": operation})


@mcp.tool()
def calc_bmi(height_cm: float, weight_kg: float) -> str:
    """按身高（厘米）与体重（千克）计算 BMI，并给出中国成人分级。"""
    return _wrap("calc_bmi", {"height_cm": height_cm, "weight_kg": weight_kg})


@mcp.tool()
def calc_energy_gap(intake_kcal: float, burn_kcal: float) -> str:
    """计算每日热量缺口（消耗-摄入）并折算成每周体重变化。"""
    return _wrap("calc_energy_gap", {"intake_kcal": intake_kcal, "burn_kcal": burn_kcal})


@mcp.tool()
def search_food_calorie(keyword: str, limit: int | None = None) -> str:
    """在本地食物成分表里检索热量（每 100 克千卡 + 常见份量）。

    keyword 为食物名关键词（如 鸡胸肉）；limit 默认 5、最多 20。查不到复合菜名。
    """
    args = {"keyword": keyword}
    if limit is not None:
        args["limit"] = limit
    return _wrap("search_food_calorie", args)


if __name__ == "__main__":
    mcp.run()      # 默认 stdio 传输
