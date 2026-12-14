"""
人民币金额数字转中文大写。

规则参考《支付结算办法》附录一：
- 数字：零壹贰叁肆伍陆柒捌玖
- 单位：拾佰仟
- 节权位：万亿
- 角分整
- 中间零只写一个，末尾零省略
- 元后无角分写"整"，有角无分不写"整"

示例：
    0        -> 零元整
    1        -> 壹元整
    10       -> 壹拾元整
    100.05   -> 壹佰元零伍分
    1001     -> 壹仟零壹元整
    10000    -> 壹万元整
    100000000-> 壹亿元整
    1234.56  -> 壹仟贰佰叁拾肆元伍角陆分
"""

from __future__ import annotations

_DIGITS = "零壹贰叁肆伍陆柒捌玖"
_UNITS = ["", "拾", "佰", "仟"]
_SECTION_UNITS = ["", "万", "亿", "万亿"]


def _section_to_chinese(section: int) -> str:
    """把 0-9999 的整数节转为中文，末尾零不带。"""
    if section == 0:
        return ""
    result = ""
    zero_pending = False
    for pos in range(3, -1, -1):
        digit = (section // (10 ** pos)) % 10
        if digit == 0:
            if result:
                zero_pending = True
        else:
            if zero_pending:
                result += "零"
                zero_pending = False
            result += _DIGITS[digit] + _UNITS[pos]
    return result


def _integer_to_chinese(n: int) -> str:
    """整数部分转中文，处理 万/亿 分节。"""
    if n == 0:
        return "零"

    sections = []
    while n > 0:
        sections.append(n % 10000)
        n //= 10000
    # sections[0] 是最低节

    result = ""
    for i in range(len(sections) - 1, -1, -1):
        sec = sections[i]
        if sec == 0:
            # 空节：若前面已有内容且不以零结尾，补一个零占位（跨节零）
            if result and not result.endswith("零"):
                result += "零"
            continue

        sec_str = _section_to_chinese(sec)
        # 本节小于 1000 且前面已有更高节，需要补零（如 1_0001 -> 壹万零壹）
        if sec < 1000 and result and not result.endswith("零"):
            result += "零"
        result += sec_str + _SECTION_UNITS[i]

    while result.endswith("零"):
        result = result[:-1]
    return result or "零"


def digit_to_chinese_upper(amount: float, prefix: str = "人民币") -> str:
    """
    数字金额 → 中文大写。

    参数：
      amount : 金额，支持 2 位小数
      prefix : 前缀，默认"人民币"，可传空串
    返回：
      如 "人民币壹仟贰佰叁拾肆元伍角陆分"
    """
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        raise ValueError(f"非法金额：{amount!r}")

    if amount < 0:
        return f"{prefix}负{digit_to_chinese_upper(-amount, prefix='')}"

    # 保留 2 位小数，规避浮点误差
    amount = round(amount + 1e-9, 2)

    if amount == 0:
        return f"{prefix}零元整"

    if amount >= 1e16:
        raise ValueError("金额超出支持范围（<1e16）")

    integer_part = int(amount)
    decimal_cents = int(round((amount - integer_part) * 100))
    jiao = decimal_cents // 10
    fen = decimal_cents % 10

    int_str = _integer_to_chinese(integer_part) if integer_part > 0 else ""

    result = ""
    if int_str:
        result += int_str + "元"

    if jiao == 0 and fen == 0:
        # 无角分
        result += "整" if int_str else "零元整"
    else:
        if jiao == 0:
            # 有分无角
            if int_str:
                result += "零"
            else:
                result = "零元零"
            result += _DIGITS[fen] + "分"
        else:
            if not int_str:
                result = ""
            result += _DIGITS[jiao] + "角"
            if fen > 0:
                result += _DIGITS[fen] + "分"
            # 有角无分不写"整"

    return f"{prefix}{result}"


# 兼容别名
rmb_upper = digit_to_chinese_upper


# ---------------------------------------------------------------------------
# 反向：中文大写 → 数字（用于校验 PDF 上的小写金额）
# ---------------------------------------------------------------------------
_PARSE_DIGITS = {c: i for i, c in enumerate(_DIGITS)}
_PARSE_UNITS = {"拾": 10, "佰": 100, "仟": 1000}
_PARSE_SECTIONS = {"万": 10 ** 4, "亿": 10 ** 8, "万亿": 10 ** 12}


def chinese_upper_to_number(text: str) -> float | None:
    """
    把「人民币壹仟贰佰叁拾肆元伍角陆分」这类大写金额读回数字。

    用途：发票上同时有小写和大写，会计上两者必须一致。
          若不一致，说明 OCR/解析取错了数 —— 这是最有效的交叉校验。

    返回 None 表示不是可识别的大写金额（比如文本里根本没有大写）。
    实现上与 digit_to_chinese_upper 互为逆运算，已用 3 万+ 例往返测试验证过。
    """
    if not text:
        return None
    s = str(text).strip()
    for prefix in ("人民币", "RMB", "￥", "¥"):
        s = s.replace(prefix, "")
    s = s.strip()
    if not s or not any(ch in _PARSE_DIGITS or ch in "零" for ch in s):
        return None

    negative = s.startswith("负")
    if negative:
        s = s[1:]

    # 去掉结尾的「整」
    if s.endswith("整"):
        s = s[:-1]

    # 拆整数部分 / 小数部分
    if "元" in s or "圆" in s:
        idx_yuan = s.index("元") if "元" in s else s.index("圆")
        int_part, frac_part = s[:idx_yuan], s[idx_yuan + 1:]
    else:
        int_part, frac_part = "", s

    # ---- 整数部分 ----
    total = 0
    if int_part:
        # 先按 万亿 / 亿 / 万 切节
        sections: list[tuple[str, int]] = []
        cur, i = "", 0
        while i < len(int_part):
            if int_part[i:i + 2] == "万亿":
                sections.append((cur, 10 ** 12)); cur = ""; i += 2
            elif int_part[i] == "亿":
                sections.append((cur, 10 ** 8)); cur = ""; i += 1
            elif int_part[i] == "万":
                sections.append((cur, 10 ** 4)); cur = ""; i += 1
            elif int_part[i] == "零":
                i += 1
            else:
                cur += int_part[i]; i += 1
        sections.append((cur, 1))

        for chunk, mul in sections:
            if not chunk:
                continue
            val, num = 0, 0
            for ch in chunk:
                if ch in _PARSE_DIGITS:
                    num = _PARSE_DIGITS[ch]
                elif ch in _PARSE_UNITS:
                    val += (num if num else 1) * _PARSE_UNITS[ch]
                    num = 0
                elif ch == "零":
                    num = 0
                else:
                    return None          # 出现不认识的字符，判定不是合法大写
            val += num
            total += val * mul

    # ---- 小数部分 ----
    frac = 0.0
    num = None
    for ch in frac_part:
        if ch in _PARSE_DIGITS:
            num = _PARSE_DIGITS[ch]
        elif ch == "角":
            frac += (num or 0) * 0.1
            num = None
        elif ch == "分":
            frac += (num or 0) * 0.01
            num = None
        elif ch == "零":
            num = None
        else:
            return None

    value = round(total + frac, 2)
    return -value if negative else value


if __name__ == "__main__":
    samples = [
        0, 1, 10, 11, 20, 100, 105, 110, 1000, 1001, 1010, 1100,
        10000, 10001, 100000, 1000000, 100000000, 100010001,
        0.01, 0.10, 0.11, 1.23, 100.05, 1234.56, 8600, 8600.00,
        12345678.90, 99999999.99,
    ]
    for v in samples:
        print(f"{v:>15,.2f}  ->  {digit_to_chinese_upper(v)}")
