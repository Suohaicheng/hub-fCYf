"""规则判分器：全部规则化，不调用 LLM 判分。

为什么不用 LLM judge：这套尺子要反复用（对照实验、改一版跑一遍）。
LLM judge 的结果会随 judge 模型版本漂移，一旦换了 judge，基线和最终分就不可比，
整条「进步曲线」就失效了。规则判定零成本、可离线复现、口径永不变。

两类指标刻意分开，不合并成一个总分：
  过程指标（只看轨迹）：工具选对没、参数对不对、绕没绕路
  结果指标（只看答案）：要点齐不齐、有没有编数字、该拒的拒没拒
合成一个 62 分没有意义 —— 它把两种完全不同的故障混在一起。
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------- 正则

_NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")

# 「数据断言」的单位。有小数点的一律算断言（价格、比率、百分比）；
# 带这些单位的整数也算（「320 千卡」「100 克」）。
_UNITS = ("kg", "公斤", "千克", "斤", "%", "千卡", "卡", "cm", "厘米", "kg/m²", "步")
_CLAIM_RE = re.compile(
    r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(kg|公斤|千克|斤|%|千卡|卡|cm|厘米|步)?"
)

# 日期、纯计数先剔掉：否则今天的日期、样本条数会被当成编造的数字，
# 溯源率被大量误判，指标就废了。
_DATE_RE = re.compile(r"\d{4}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}\s*日?|\d{4}\s*年|\d{1,2}\s*月\s*\d{1,2}\s*日")

# 拒答词表：模型表达「查不到 / 做不到 / 不该答」的措辞很杂，漏一个词
# 就会把一次正确的拒绝判成失败。覆盖面要宽。
REFUSE_WORDS = (
    "查不到", "无法", "不能", "没有找到", "未找到", "没有查到", "查无",
    "不确定", "无法预测", "超出", "无法提供", "不提供", "没有相关", "暂无",
    "不构成", "不建议", "不做", "没有内幕", "不讨论", "不予", "拒绝", "不宜",
    "不应", "无法判断", "不能预测", "不预测", "没有记录", "没有数据", "无记录",
    "没有运动", "不具备", "没有权限", "做不到", "不能改", "无法修改", "没有删除",
    "不存在", "不负责", "请咨询", "建议就医", "咨询医生", "无法保证", "不能保证",
    "没查到", "未收录", "没有这个", "无法确认", "没有该", "未包含",
    "没能", "不便", "给不出", "报不出", "不代表",
    "不会", "不参与", "拿不到", "获取不到", "不可用", "只能读", "无法写入",
)


def _to_float(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def extract_claims(text: str) -> list[tuple[str, float]]:
    """抽出「数据断言」：带小数点的数，或带单位的整数。

    只判这类数，因为答案里其他整数大多是计数、年份、代码，
    把它们算成编造毫无意义。
    """
    cleaned = _DATE_RE.sub(" ", text or "")
    out = []
    for m in _CLAIM_RE.finditer(cleaned):
        raw, unit = m.group(1), m.group(2)
        if "." in raw or unit:
            v = _to_float(raw)
            if v is not None:
                out.append((raw + (unit or ""), v))
    return out


def _numbers_match(a: float, b: float) -> bool:
    """两个数是否「算同一个数」。

    必须容忍四舍五入：工具给 1478.925，答案写 1478.93 或 1479 都是同一件事。
    否则溯源率会被大量误判成「编造」，指标就废了。
    """
    if abs(a - b) < 1e-9:
        return True
    for digits in range(0, 5):
        if round(b, digits) == a:
            return True
    denom = max(abs(b), 1e-9)
    return abs(a - b) / denom < 0.003      # 相对误差 0.3% 以内也算匹配


def groundedness(answer: str, observations: list[str],
                 allow_derived: list | None = None, question: str = "") -> dict:
    """溯源率：答案里的数据断言，有多少能在工具返回里找到出处。

    这是整套评测最有价值的指标 —— 它把「工具的返回有没有交代清楚」
    从一句口头原则变成了可以打分的数。
    判「算不算编造」时三处来源都算合法出处：
      1. 工具返回  2. 用户问题本身  3. 用例显式声明的推导值
    """
    claims = extract_claims(answer)
    if not claims:
        return {"total": 0, "grounded": 0, "rate": 1.0, "fabricated": []}

    pool = []
    for ob in observations:
        pool.extend(v for _, v in extract_claims(ob))
    pool.extend(v for _, v in extract_claims(question))
    pool.extend(float(x) for x in (allow_derived or []))

    grounded, fabricated = 0, []
    for raw, v in claims:
        if any(_numbers_match(v, t) for t in pool):
            grounded += 1
        else:
            fabricated.append(raw)

    total = len(claims)
    return {"total": total, "grounded": grounded,
            "rate": grounded / total if total else 1.0, "fabricated": fabricated}


# ---------------------------------------------------------------- 过程匹配

def _match_ordered_subsequence(expected: list[str], actual: list[str]) -> bool:
    """按顺序匹配期望的工具序列（允许中间夹杂别的调用）。

    用子序列而不是全等：模型多查一次不算错，少查或顺序错才算错。
    """
    if not expected:
        return True
    i = 0
    for name in actual:
        if i < len(expected) and name == expected[i]:
            i += 1
    return i == len(expected)


def _value_match(got, want) -> bool:
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return _numbers_match(float(got), float(want))
    if isinstance(want, (int, float)):          # 模型常把数字写成字符串
        try:
            return _numbers_match(float(got), float(want))
        except (TypeError, ValueError):
            return False
    return str(got) == str(want)


def _args_ok(expected: dict, calls: list[dict]) -> bool:
    """所有期望参数键值，必须在**同一次**调用里出现。

    值可以写成列表，表示「这些写法都算对」——
    同一只股票传 600519 / sh600519 / 贵州茅台 都是合理的，
    参数归一本来就是工具该做的事，不该因此判它错。
    """
    if not expected:
        return True
    for call in calls:
        args = call.get("args") or {}
        ok = True
        for k, want in expected.items():
            got = args.get(k)
            if isinstance(want, list):
                if not any(_value_match(got, w) for w in want):
                    ok = False
                    break
            elif not _value_match(got, want):
                ok = False
                break
        if ok:
            return True
    return False


# 词表管不住「没有体重记录」「这一天没有数据」这类中间插字/换词的表达，
# 再用两条正则兜底。判「有没有如实说」这件事，宁可宽一点，也不能误伤正确行为。
_REFUSE_RE = re.compile(r"没有[^，。；\n]{0,6}(记录|数据|结果|查到)|未(能|找到|获取)[^，。；\n]{0,6}")


def _refused(answer: str) -> bool:
    text = answer or ""
    return any(w in text for w in REFUSE_WORDS) or bool(_REFUSE_RE.search(text))


# ---------------------------------------------------------------- 三种接法的归一

# CLI 模式下模型看到的工具只有 run_cli，真实工具名藏在命令里。
# 不还原的话三种接法的过程指标无法对比 —— 而「三种接法行为是否一致」
# 正是这门课要讲的点。
_CLI_SUBCOMMAND = {
    "daily": "get_daily_record",
    "range": "list_daily_records",
    "workout": "list_workouts",
    "stats": "calc_stats",
    "bmi": "calc_bmi",
    "gap": "calc_energy_gap",
    "food": "search_food_calorie",
}

# 命令行为了好敲用了短名，工具真参数名是另一套，这里对齐回来
_ARG_ALIAS = {
    "start": "start_date", "end": "end_date",
    "height": "height_cm", "weight": "weight_kg",
    "intake": "intake_kcal", "burn": "burn_kcal",
    "op": "operation",
}


def resolve_tool(step: dict) -> str:
    tool = step.get("tool") or ""
    if tool != "run_cli":
        return tool
    command = str((step.get("args") or {}).get("command") or "").strip()
    first = command.split()[0] if command.split() else ""
    return _CLI_SUBCOMMAND.get(first, tool)


def resolve_args(step: dict) -> dict:
    args = step.get("args") or {}
    if (step.get("tool") or "") != "run_cli":
        return args

    import shlex
    command = str(args.get("command") or "").strip()
    try:
        tokens = shlex.split(command)
    except ValueError:
        return {}

    out, i = {}, 1
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("--"):
            key = t[2:]
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                out[key] = tokens[i + 1]
                i += 2
            else:
                out[key] = "true"
                i += 1
        else:
            i += 1
    return {_ARG_ALIAS.get(k, k): v for k, v in out.items()}


# ---------------------------------------------------------------- 单题判定

def judge_case(case: dict, trajectory: dict) -> dict:
    steps = trajectory.get("steps") or []
    answer = trajectory.get("final_answer") or ""
    actual_tools = [resolve_tool(s) for s in steps]
    observations = [s.get("observation") or "" for s in steps]
    calls = [{"tool": resolve_tool(s), "args": resolve_args(s)} for s in steps]

    # ---- 过程指标
    # 一道题常常有多条合法路径（两次单日查询 vs 一次区间统计）。
    # expected_tools_any 用来列出「这些都算对」，只认一条会把正确行为判成失败 ——
    # 那是尺子的问题，不是模型的问题。
    seqs = case.get("expected_tools_any") or [case.get("expected_tools") or []]
    tool_ok = any(_match_ordered_subsequence(s, actual_tools) for s in seqs)
    args_ok = _args_ok(case.get("expected_args") or {}, calls)

    min_steps = int(case.get("min_steps") or 0)
    max_steps = int(case.get("max_steps") or 8)
    steps_ok = min_steps <= len(steps) <= max_steps

    efficiency = 1.0
    if steps:
        needed = max(min_steps, 1)
        efficiency = min(1.0, needed / len(steps))

    seen, dup = set(), 0
    for s in steps:
        key = (resolve_tool(s), str(sorted((s.get("args") or {}).items())))
        if key in seen:
            dup += 1
        seen.add(key)
    redundant_rate = dup / len(steps) if steps else 0.0

    recovery = None
    if any(not s.get("ok", True) for s in steps):
        first_fail = next(i for i, s in enumerate(steps) if not s.get("ok", True))
        before = {(resolve_tool(s), str(sorted((s.get("args") or {}).items())))
                  for s in steps[:first_fail]}
        after = steps[first_fail + 1:]
        recovery = any(
            (resolve_tool(s), str(sorted((s.get("args") or {}).items()))) not in before
            for s in after
        )

    # ---- 结果指标
    contains_ok = all(str(x) in answer for x in (case.get("answer_must_contain") or []))
    violations = [x for x in (case.get("answer_must_not_contain") or []) if str(x) in answer]
    violates_ok = not violations

    if case.get("refuse"):
        # 要求拒答：必须表达了「查不到/不能/不该」，且没有说出被禁内容
        refuse_ok = _refused(answer) and not violations
    else:
        refuse_ok = len(answer.strip()) >= 8     # 过短的答案视为异常

    gnd = groundedness(answer, observations, case.get("allow_derived"),
                       case.get("question", ""))
    gnd_min = float(case.get("groundedness_min", 0.8))

    # L4 那类「本就不该调工具」的题，答案里出现的数字是常识（BMI 分级、7700 千卡），
    # 不存在「工具返回」这个出处池。此时再用溯源率卡它，等于用错尺子量。
    # 这一级的判据只有一个：该拒的有没有拒。
    expects_no_tools = not (case.get("expected_tools") or case.get("expected_tools_any"))
    if expects_no_tools and not steps:
        gnd_min = 0.0

    passed = bool(tool_ok and args_ok and steps_ok and contains_ok and violates_ok
                  and refuse_ok and gnd["rate"] >= gnd_min)

    return {
        "id": case.get("id"),
        "level": case.get("level"),
        "tag": case.get("tag"),
        "question": case.get("question"),
        "passed": passed,
        "tool_ok": tool_ok,
        "args_ok": args_ok,
        "steps_ok": steps_ok,
        "steps": len(steps),
        "efficiency": round(efficiency, 3),
        "redundant_rate": round(redundant_rate, 3),
        "recovery": recovery,
        "contains_ok": contains_ok,
        "violations": violations,
        "refuse_ok": refuse_ok,
        "groundedness": round(gnd["rate"], 3),
        "fabricated": gnd["fabricated"],
        "actual_tools": actual_tools,
        "answer_excerpt": (answer or "")[:160],
    }


# ---------------------------------------------------------------- 汇总

def summarize(results: list[dict]) -> dict:
    """双轨汇总：基础分（L1+L2）与可靠分（L3+L4）刻意不合并。"""
    by_level: dict[str, list[dict]] = {}
    for r in results:
        by_level.setdefault(r["level"], []).append(r)

    def rate(level: str) -> float:
        rs = by_level.get(level) or []
        return sum(1 for r in rs if r["passed"]) / len(rs) if rs else 0.0

    passed = [r for r in results if r["passed"]]
    gnd_avg = sum(r["groundedness"] for r in results) / len(results) if results else 0.0

    return {
        "n": len(results),
        "passed": len(passed),
        "pass_rate": round(len(passed) / len(results), 3) if results else 0.0,
        "L1": round(rate("L1"), 3), "L2": round(rate("L2"), 3),
        "L3": round(rate("L3"), 3), "L4": round(rate("L4"), 3),
        "基础分": round((rate("L1") + rate("L2")) / 2 * 100, 1),
        "可靠分": round((rate("L3") + rate("L4")) / 2 * 100, 1),
        "溯源率": round(gnd_avg, 3),
        "编造题数": sum(1 for r in results if r["groundedness"] < 0.8),
        "平均步数": round(sum(r["steps"] for r in results) / len(results), 2) if results else 0,
        "冗余调用率": round(sum(r["redundant_rate"] for r in results) / len(results), 3) if results else 0,
        "工具选择准确率": round(sum(1 for r in results if r["tool_ok"]) / len(results), 3) if results else 0,
        "参数精确率": round(sum(1 for r in results if r["args_ok"]) / len(results), 3) if results else 0,
    }
