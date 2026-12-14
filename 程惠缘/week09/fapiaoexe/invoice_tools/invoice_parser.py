"""
PDF 发票要素抽取。

支持两种输入：
  1. 文本型 PDF（电子发票、增值税普票/专票电子版）→ pdfplumber 抽文字 + 正则
  2. 扫描型 PDF（纸质拍照/扫描）→ 可选 OCR（rapidocr-onnxruntime + pymupdf）

抽取字段：
  amount      价税合计（小写）
  amount_cn   价税合计（大写，PDF 上原本就带的那种，可交叉验证）
  invoice_no  发票号码
  date        开票日期 YYYY-MM-DD
  seller      销售方名称（尽力而为）
  buyer       购买方名称（尽力而为）
"""

from __future__ import annotations

import logging
import re
from io import BytesIO
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 正则模式（按优先级）
# ---------------------------------------------------------------------------
_NUM = r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]{1,2})?"

_AMOUNT_PATTERNS: List[re.Pattern] = [
    # 1) 价税合计 …（小写）¥xxx —— 增值税发票最常见写法；中间可能换行，用 [\s\S] 跨行
    re.compile(rf"价税合计[\s\S]{{0,60}}?[（(]\s*小写\s*[)）]\s*[¥￥]?\s*({_NUM})"),
    # 2) 单独出现「（小写）¥xxx」
    re.compile(rf"[（(]\s*小写\s*[)）]\s*[¥￥]?\s*({_NUM})"),
    # 3) 价税合计附近出现 ¥xxx（没写「小写」两字，但仍在价税合计一带）
    re.compile(rf"价税合计[\s\S]{{0,60}}?[¥￥]\s*({_NUM})"),
    # 4) 价税合计：xxx（没有货币符号）
    re.compile(rf"价税合计[：:\s]*[¥￥]?\s*({_NUM})"),
    # ---- 以下为弱匹配：可能取到不含税金额，会被标成「不可信」，交给大小写交叉校验兜底 ----
    re.compile(rf"[¥￥]\s*({_NUM})"),
    re.compile(rf"合\s*计\s*金?\s*额?[：:\s]*[¥￥]?\s*({_NUM})"),
    re.compile(rf"总\s*金?\s*额?[：:\s]*[¥￥]?\s*({_NUM})"),
    re.compile(rf"(?:Amount|Total)\s*[：:\s]*[¥￥]?\s*({_NUM})", re.IGNORECASE),
]

# 中文大写金额（PDF 原文自带的那种）
_CN_AMOUNT_CHARS = "零壹贰叁肆伍陆柒捌玖拾佰仟万亿圆元角分整"

# 「（大写）：壹佰零陆圆整」—— 中间有「：」是常态，必须允许
_CN_UPPER_PATTERN = re.compile(
    r"[（(]\s*大写\s*[)）]\s*[：:]?\s*([零壹贰叁肆伍陆柒捌玖拾佰仟万亿圆元角分整]{2,40})"
)
# 兜底：不靠「猜正则」，而是先抓连续的大写金额字符段，再用反向解析器验证它是不是合法金额
_CN_UPPER_RUN = re.compile(rf"[{_CN_AMOUNT_CHARS}]{{3,}}")

_INVOICE_NO_PATTERNS = [
    re.compile(r"发票号码\s*[：:]\s*([0-9]{8,20})"),
    re.compile(r"No\s*[：:]?\s*([0-9]{8,20})", re.IGNORECASE),
    re.compile(r"Invoice\s*(?:No\.?|Number)\s*[：:]?\s*([0-9A-Za-z\-]{6,32})", re.IGNORECASE),
]

_DATE_PATTERNS = [
    re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日"),
    re.compile(r"开票日期\s*[：:]\s*(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})"),
    re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})"),
    re.compile(r"Date\s*[：:]?\s*(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", re.IGNORECASE),
]

_SELLER_PATTERN = re.compile(r"销售方[\s\S]{0,40}?名\s*称\s*[：:]\s*([^\n:：]{2,60})")
_BUYER_PATTERN = re.compile(r"购买方[\s\S]{0,40}?名\s*称\s*[：:]\s*([^\n:：]{2,60})")

# 名称后面常见的「下一栏」标记：用 alternation 精确切，不要写成字符类
_PARTY_STOP = re.compile(
    r"(?:纳税人识别号|纳税识别号|统一社会信用代码|纳税人识别码|地址、电话|地址|开户行|"
    r"taxpayer\s*identification|统一社会)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# PDF 文字抽取
# ---------------------------------------------------------------------------
def extract_text_from_pdf(pdf_bytes: bytes) -> tuple[str, str]:
    """
    返回 (text, source)；source ∈ {"pdfplumber","pypdf",""}
    """
    try:
        import pdfplumber  # 优先，中文/表格更稳
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            text = "\n".join((p.extract_text() or "") for p in pdf.pages)
        if text.strip():
            return text, "pdfplumber"
    except Exception as e:
        logger.warning("pdfplumber 抽取失败：%s", e)

    try:
        from pypdf import PdfReader
        r = PdfReader(BytesIO(pdf_bytes))
        text = "\n".join((p.extract_text() or "") for p in r.pages)
        if text.strip():
            return text, "pypdf"
    except Exception as e:
        logger.warning("pypdf 抽取失败：%s", e)

    return "", ""


def ocr_pdf(pdf_bytes: bytes, dpi: int = 200) -> tuple[str, str]:
    """
    扫描型 PDF 走 OCR。依赖：rapidocr-onnxruntime + pymupdf。
    未安装依赖时返回空串。
    """
    try:
        import fitz  # pymupdf
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as e:
        logger.info("OCR 依赖未安装（rapidocr-onnxruntime + pymupdf），跳过：%s", e)
        return "", ""

    try:
        ocr = RapidOCR()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        lines: List[str] = []
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            img_bytes = pix.tobytes("png")
            result, _ = ocr(img_bytes)
            if result:
                for item in result:
                    # item = [box, text, score]
                    lines.append(item[1])
        return "\n".join(lines), "ocr"
    except Exception as e:
        logger.warning("OCR 失败：%s", e)
        return "", ""


# ---------------------------------------------------------------------------
# 字段解析
# ---------------------------------------------------------------------------
def _clean_number(raw: str) -> Optional[float]:
    try:
        val = float(raw.replace(",", "").strip())
        if 0.001 <= val <= 1e10:
            return round(val, 2)
    except (ValueError, AttributeError):
        pass
    return None


def parse_amount(text: str) -> Optional[float]:
    """按模式优先级依次尝试；返回第一个合理值。"""
    if not text:
        return None
    for pat in _AMOUNT_PATTERNS:
        for m in pat.finditer(text):
            val = _clean_number(m.group(1))
            if val is not None:
                return val
    return None


def parse_amount_detail(text: str) -> Dict:
    """
    更可靠的金额抽取（带交叉校验）。

    为什么需要它：
      1. 弱模式 `[¥￥](数字)` 会命中**第一个** ¥。发票上常有「金额 ¥100 / 税额 ¥13 /
         价税合计 ¥113」，直接取第一个就会少算 13%。所以必须判断「这个数可不可信」。
      2. 增值税发票同时印有小写和大写金额，会计上两者必须一致。
         把大写反解成数字来比对，是最有效的一道闸。

    返回：
      amount     : 最终金额（无法确定时为 None）
      confident  : 是否可信（高优先级模式命中，或与大写一致）
      source     : 这个数从哪来的（排查用）
      cn_amount  : 由大写反解出来的金额（没有大字则为 None）
      warnings   : 需要告诉用户的问题
    """
    out: Dict = {"amount": None, "confident": False, "source": "",
                 "cn_amount": None, "warnings": []}
    if not text:
        out["warnings"].append("没有可解析的文本")
        return out

    cn_text = parse_amount_cn(text)
    cn_val = None
    if cn_text:
        try:
            from .amount_cn import chinese_upper_to_number
            cn_val = chinese_upper_to_number(cn_text)
        except Exception:
            cn_val = None
    out["cn_amount"] = cn_val

    # 每个模式只取第一个候选，并记录模式的优先级下标
    candidates: List[tuple] = []
    for idx, pat in enumerate(_AMOUNT_PATTERNS):
        for m in pat.finditer(text):
            val = _clean_number(m.group(1))
            if val is not None:
                candidates.append((val, idx))
                break

    if not candidates:
        if cn_val is not None:
            out.update(amount=cn_val, confident=True, source="大写（小写未识别）")
            out["warnings"].append("小写金额未识别，已采用大写金额")
        else:
            out["warnings"].append("金额未识别")
        return out

    # 有大写时，以大写为准去对齐候选
    if cn_val is not None:
        tol = max(0.01, cn_val * 0.0005)
        for val, idx in candidates:
            if abs(val - cn_val) <= tol:
                out.update(amount=val, confident=True,
                           source=f"小写(模式{idx}) 与大写一致")
                return out
        out.update(amount=cn_val, confident=True, source="大写（小写与大写不一致）")
        cand = sorted({round(v, 2) for v, _ in candidates})
        out["warnings"].append(
            f"小写与大写不一致：小写候选 {cand}，大写 {cn_val}；已采用大写，请人工核对")
        return out

    # 没有大写：取优先级最高的候选，并标注可信度
    val, idx = min(candidates, key=lambda x: x[1])
    out["amount"] = val
    out["source"] = f"小写(模式{idx})"
    out["confident"] = idx <= 3          # 前两个模式都带「价税合计 / 小写」字样
    if not out["confident"]:
        out["warnings"].append(
            "金额来自弱匹配（发票上没有「价税合计/小写」字样），可能取到不含税金额，请人工核对")
    return out


def parse_amount_cn(text: str) -> Optional[str]:
    """抽取 PDF 上原本的中文大写金额（用来和小写交叉校验）。"""
    if not text:
        return None
    m = _CN_UPPER_PATTERN.search(text)
    if m:
        cand = m.group(1).strip()
        if "元" in cand or "圆" in cand:
            return cand
    # 兜底：抓连续大写字符段，用反向解析器验证 —— 只有真能解出数字的才算
    try:
        from .amount_cn import chinese_upper_to_number
    except Exception:
        return None
    for run in _CN_UPPER_RUN.finditer(text):
        s = run.group(0)
        if ("元" in s or "圆" in s) and chinese_upper_to_number(s) is not None:
            return s
    return None


def parse_invoice_no(text: str) -> Optional[str]:
    if not text:
        return None
    for pat in _INVOICE_NO_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).strip()
    return None


def parse_date(text: str) -> Optional[str]:
    if not text:
        return None
    for pat in _DATE_PATTERNS:
        m = pat.search(text)
        if m:
            try:
                y, mo, d = m.groups()
                y, mo, d = int(y), int(mo), int(d)
                if 1900 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
                    return f"{y:04d}-{mo:02d}-{d:02d}"
            except (ValueError, TypeError):
                continue
    return None


def parse_party(text: str, pattern: re.Pattern) -> Optional[str]:
    """抽取销售方 / 购买方名称。

    注意：这里**必须用 alternation（多个词之一）而不是字符类**。
    旧写法 `re.split(r"[ taxpayer identification|纳税人识别号|统一社会]", name)`
    是字符类 —— 会按「税 / 人 / 一 / 会 / 社 / 号 / t / a / x ...」这些**单个字符**切，
    于是「苏州工业园区税务局」被切成「苏州工业园区」、「中国石化第一销售分公司」被切成「中国石化第」。
    """
    if not text:
        return None
    m = pattern.search(text)
    if m:
        name = m.group(1).strip()
        name = _PARTY_STOP.split(name)[0].strip(" \t　|:：")
        if 2 <= len(name) <= 60:
            return name
    return None


# ---------------------------------------------------------------------------
# 对外主接口
# ---------------------------------------------------------------------------
def parse_invoice(pdf_bytes: bytes, enable_ocr: bool = False) -> Dict:
    """
    解析单张 PDF 发票。
    返回：
      {
        "amount": 1234.56 | None,
        "amount_cn": "壹仟贰佰叁拾肆元伍角陆分" | None,   # PDF 原文里的大写
        "invoice_no": "..." | None,
        "date": "2026-08-15" | None,
        "seller": "..." | None,
        "buyer": "..." | None,
        "text_source": "pdfplumber" | "pypdf" | "ocr" | "none",
        "text_length": 1234,
        "snippet": "前 200 字，用于调试",
        "warnings": ["金额未识别", ...]
      }
    """
    if not pdf_bytes:
        return {"error": "空 PDF", "text_source": "none", "warnings": ["空文件"]}

    text, source = extract_text_from_pdf(pdf_bytes)

    # 文本层拿不到内容，尝试 OCR
    if not text.strip() and enable_ocr:
        text, source = ocr_pdf(pdf_bytes)

    warnings: List[str] = []
    if not text.strip():
        warnings.append("PDF 无文本层，且未启用/未安装 OCR")

    amount_detail = parse_amount_detail(text)
    amount = amount_detail["amount"]
    amount_cn = parse_amount_cn(text)
    invoice_no = parse_invoice_no(text)
    date_str = parse_date(text)
    seller = parse_party(text, _SELLER_PATTERN)
    buyer = parse_party(text, _BUYER_PATTERN)
    warnings.extend(amount_detail.get("warnings") or [])

    if amount is None:
        warnings.append("金额未识别")
    if invoice_no is None:
        warnings.append("发票号未识别")
    if date_str is None:
        warnings.append("开票日期未识别")

    return {
        "amount": amount,
        "amount_confident": amount_detail["confident"],
        "amount_source": amount_detail["source"],
        "cn_amount": amount_detail["cn_amount"],
        "amount_cn": amount_cn,
        "invoice_no": invoice_no,
        "date": date_str,
        "seller": seller,
        "buyer": buyer,
        "text_source": source or "none",
        "text_length": len(text),
        "snippet": text[:200].replace("\n", " | "),
        "warnings": warnings,
    }


def parse_invoices_batch(
    pdf_bytes_list: List[bytes],
    enable_ocr: bool = False,
    filenames: Optional[List[str]] = None,
) -> List[Dict]:
    """批量解析，返回结果 list；顺序与输入一致。"""
    results = []
    for i, data in enumerate(pdf_bytes_list):
        info = parse_invoice(data, enable_ocr=enable_ocr)
        if filenames and i < len(filenames):
            info["filename"] = filenames[i]
        info["index"] = i + 1
        results.append(info)
    return results


def summarize(results: List[Dict]) -> Dict:
    """汇总批量结果，便于 API 直接返回。"""
    total = 0.0
    success = 0
    for r in results:
        if r.get("amount") is not None:
            total += r["amount"]
            success += 1
    return {
        "count": len(results),
        "success": success,
        "failed": len(results) - success,
        "success_rate": round(success / len(results), 3) if results else 0,
        "amount_total": round(total, 2),
    }
