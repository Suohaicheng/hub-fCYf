"""
报销 Excel 生成模块。

基于 invoice_tools/templates/报销单模板.xlsx 模板填充数据：
  - 报销明细区（发票行项）
  - 餐补明细区（按月工作日 × 每日补贴）
  - 合计 / 总合计公式自动适配行数
若模板不存在则回退到纯代码生成。
"""

from __future__ import annotations

import calendar
import logging
import sys
from copy import copy
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from typing import List, Optional

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .amount_cn import digit_to_chinese_upper
from .workday import count_workdays_str

logger = logging.getLogger(__name__)

# 模板路径：兼容 PyInstaller 打包（打包后资源被解压到 sys._MEIPASS）
if getattr(sys, "frozen", False):
    _BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    TEMPLATE_PATH = _BASE_DIR / "invoice_tools" / "templates" / "报销单模板.xlsx"
else:
    TEMPLATE_PATH = Path(__file__).parent / "templates" / "报销单模板.xlsx"

# 模板结构常量（行号基于原始模板）
_TPL_APPLICANT_CELL = "B1"
_TPL_REIMBURSE_DATA_START = 5    # 报销明细数据起始行
_TPL_REIMBURSE_DATA_ROWS = 7     # 报销明细数据行数 (5-11)
_TPL_MEAL_TITLE_ROW = 14         # 餐补明细标题行
_TPL_MEAL_HEADER_ROW = 15        # 餐补明细表头行
_TPL_MEAL_DATA_START = 16        # 餐补明细数据起始行（也是模板保留的唯一“样例行”）
_TPL_MEAL_DATA_ROWS = 1          # 模板保留的数据行数；月份更多时按该行样式逐行复制

_HEADER_FILL = PatternFill("solid", fgColor="4472C4")
_HEADER_FONT = Font(bold=True, color="FFFFFF", size=11)
_TOTAL_FILL = PatternFill("solid", fgColor="FFF2CC")
_TOTAL_FONT = Font(bold=True, size=11)
_CENTER = Alignment(horizontal="center", vertical="center")
_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
_THIN = Side(border_style="thin", color="B4B4B4")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)


def build_reimburse_excel(
    months: List[str],
    daily_amount: float,
    applicant: str = "",
    department: str = "",
    remark: str = "",
    need_review: bool = False,
    review_id: Optional[str] = None,
    invoices: Optional[List[dict]] = None,
) -> bytes:
    """
    生成报销 Excel 字节流。

    优先使用 templates/报销单模板.xlsx 模板填充；模板不存在时回退到纯代码生成。

    参数：
      months        : ["2026-08", "2026-09"]
      daily_amount  : 每日餐补额（元）
      applicant     : 报销人
      department    : 部门 / 所属项目
      remark        : 备注
      need_review   : 是否触发高额审核
      review_id     : 审核单号
      invoices      : 发票抽取结果列表，每项 {invoice_no, date, amount, seller, filename}
    """
    if not months:
        raise ValueError("months 不能为空")
    if daily_amount < 0:
        raise ValueError("daily_amount 必须为非负数")

    if TEMPLATE_PATH.exists():
        try:
            return _build_from_template(
                months=months,
                daily_amount=daily_amount,
                applicant=applicant,
                department=department,
                remark=remark,
                need_review=need_review,
                review_id=review_id,
                invoices=invoices,
            )
        except Exception as e:
            logger.warning("模板填充失败，回退到代码生成: %s", e, exc_info=True)

    return _build_from_scratch(
        months=months,
        daily_amount=daily_amount,
        applicant=applicant,
        department=department,
        remark=remark,
        need_review=need_review,
        review_id=review_id,
        invoices=invoices,
    )


# ---------------------------------------------------------------------------
# 模板填充
# ---------------------------------------------------------------------------
def _copy_row_style(ws, src_row: int, dst_row: int, max_col: int) -> None:
    """把 src_row 每列的完整样式复制到 dst_row。

    openpyxl 的 insert_rows 不会给新行带上样式，因此需要从模板的“样例行”手动复制
    （边框 / 填充 / 字体 / 数字格式 / 对齐）。_style 是完整的 StyleArray，copy 后赋值最保真。
    """
    for col in range(1, max_col + 1):
        src = ws.cell(row=src_row, column=col)
        if src.has_style:
            ws.cell(row=dst_row, column=col)._style = copy(src._style)


def _remerge(ws, row: int, col_start: int, col_end: int) -> None:
    """确保某行的 [col_start, col_end] 处于合并状态（先解除同名合并再重建）。

    insert_rows 不会移动已有合并区域，合计/总合计行位移后需重建合并。
    """
    rng = f"{get_column_letter(col_start)}{row}:{get_column_letter(col_end)}{row}"
    if rng in {str(m) for m in ws.merged_cells.ranges}:
        ws.unmerge_cells(rng)
    ws.merge_cells(start_row=row, start_column=col_start, end_row=row, end_column=col_end)


def _build_from_template(
    months: List[str],
    daily_amount: float,
    applicant: str,
    department: str,
    remark: str,
    need_review: bool,
    review_id: Optional[str],
    invoices: Optional[List[dict]],
) -> bytes:
    """基于模板 xlsx 填充餐补明细区数据并返回字节流。

    报销明细区保持模板原样不动，仅填充餐补明细区。
    模板只保留 1 行带样式的数据行；月份更多时按该行样式逐行复制，
    并重建被 insert_rows 打乱的合并单元格与求和公式。
    """
    wb = load_workbook(str(TEMPLATE_PATH))
    ws = wb.active
    max_col = 8

    # --- 报销人 ---
    ws[_TPL_APPLICANT_CELL] = applicant or ""

    n = len(months)
    meal_data_start = _TPL_MEAL_DATA_START              # 16：第一个数据行（模板样例行）
    tpl_rows = _TPL_MEAL_DATA_ROWS                       # 1：模板保留的数据行数
    meal_total_row_tpl = meal_data_start + tpl_rows      # 17：模板中的餐补合计行
    grand_total_row_tpl = meal_total_row_tpl + 1         # 18：模板中的总合计行
    reimburse_total_row = _TPL_REIMBURSE_DATA_START + _TPL_REIMBURSE_DATA_ROWS  # 12

    # 模板样例行的行高，供复制到新增行
    ref_height = ws.row_dimensions[meal_data_start].height

    # 月份数超过模板行数时，在合计行前插入额外行
    extra = max(0, n - tpl_rows)
    if extra > 0:
        # insert_rows 不会移动合并区域：先解除合计/总合计的合并，插入后再重建
        for r in (meal_total_row_tpl, grand_total_row_tpl):
            rng = f"A{r}:D{r}"
            if rng in {str(m) for m in ws.merged_cells.ranges}:
                ws.unmerge_cells(rng)
        ws.insert_rows(meal_total_row_tpl, extra)

    meal_total_row = meal_total_row_tpl + extra
    grand_total_row = grand_total_row_tpl + extra

    # 写入每个月的数据行，并把模板样例行（第一行）的样式复制到每一行
    for i, m in enumerate(months):
        row = meal_data_start + i
        year, mon = int(m.split("-")[0]), int(m.split("-")[1])
        first_day = date(year, mon, 1)
        last_day = date(year, mon, calendar.monthrange(year, mon)[1])
        workdays = count_workdays_str(m)

        ws.cell(row=row, column=1).value = first_day     # 时间自
        ws.cell(row=row, column=2).value = last_day      # 时间止
        ws.cell(row=row, column=3).value = workdays      # 出勤天数
        ws.cell(row=row, column=4).value = "餐补"        # 明细
        # 金额：外面套 ROUND(...,2)，否则每日金额带 3 位以上小数时，
        # Excel 的「不四舍五入累加」会和 Python 侧 round(天数*日额,2) 差几分钱，
        # 导致回话里的大写金额和表格里的数字对不上。
        daily_repr = f"{daily_amount:g}"
        ws.cell(row=row, column=5).value = f"=ROUND(C{row}*{daily_repr},2)"  # 金额
        ws.cell(row=row, column=6).value = None          # 发票张数
        ws.cell(row=row, column=7).value = remark or ""  # 备注

        # 复制模板样例行样式（对新插入的行尤为必要）
        _copy_row_style(ws, meal_data_start, row, max_col)
        if ref_height:
            ws.row_dimensions[row].height = ref_height

    # 餐补合计行：重建 A:D 合并 + 求和公式
    _remerge(ws, meal_total_row, 1, 4)
    ws.cell(row=meal_total_row, column=1).value = "合计"
    ws.cell(row=meal_total_row, column=5).value = (
        f"=SUM(E{meal_data_start}:E{meal_data_start + n - 1})"
    )

    # 总合计行（报销明细合计 + 餐补合计）
    _remerge(ws, grand_total_row, 1, 4)
    ws.cell(row=grand_total_row, column=1).value = "总合计"
    ws.cell(row=grand_total_row, column=5).value = (
        f"=SUM(E{reimburse_total_row},E{meal_total_row})"
    )

    # --- 高额审核提示 ---
    if need_review:
        tip_row = grand_total_row + 2
        ws.cell(row=tip_row, column=1).value = (
            f"⚠ 本报销金额已超过阈值，需高额审核。审核单号：{review_id or '待生成'}"
        )
        ws.cell(row=tip_row, column=1).font = Font(bold=True, color="C00000")
        ws.merge_cells(start_row=tip_row, start_column=1, end_row=tip_row, end_column=max_col)

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _parse_date(s: str) -> Optional[date]:
    """尝试把字符串解析为 date，支持常见格式。"""
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%Y年%m月%d日"):
        try:
            return datetime.strptime(s.strip(), fmt).date()
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------
# 回退：纯代码生成（模板不存在时）
# ---------------------------------------------------------------------------
def _build_from_scratch(
    months: List[str],
    daily_amount: float,
    applicant: str,
    department: str,
    remark: str,
    need_review: bool,
    review_id: Optional[str],
    invoices: Optional[List[dict]],
) -> bytes:
    """无模板时纯代码生成 Excel。"""
    wb = Workbook()
    ws = wb.active
    ws.title = "报销明细"

    ws.append(["发票报销明细表"])
    ws.merge_cells("A1:E1")
    ws["A1"].font = Font(bold=True, size=14)
    ws["A1"].alignment = _CENTER
    ws.row_dimensions[1].height = 24

    ws.append(["申请人", applicant or "-", "部门", department or "-",
               f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}"])
    for c in ws[2]:
        c.alignment = _LEFT

    ws.append([])

    header_row = ws.max_row + 1
    headers = ["月份", "工作日(天)", "每日报销额(元)", "本月合计(元)", "备注"]
    ws.append(headers)
    for col_idx, _ in enumerate(headers, start=1):
        cell = ws.cell(row=header_row, column=col_idx)
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL
        cell.alignment = _CENTER
        cell.border = _BORDER

    total = 0.0
    for m in months:
        days = count_workdays_str(m)
        subtotal = round(days * float(daily_amount), 2)
        total += subtotal
        ws.append([m, days, float(daily_amount), subtotal, remark])
        r = ws.max_row
        for col in range(1, 6):
            ws.cell(row=r, column=col).border = _BORDER
            ws.cell(row=r, column=col).alignment = _CENTER if col != 5 else _LEFT

    ws.append([])
    ws.append(["合计", "", "", round(total, 2), ""])
    total_row = ws.max_row
    ws.merge_cells(start_row=total_row, start_column=1,
                   end_row=total_row, end_column=3)
    for col in range(1, 6):
        c = ws.cell(row=total_row, column=col)
        c.font = _TOTAL_FONT
        c.fill = _TOTAL_FILL
        c.border = _BORDER
        c.alignment = _CENTER

    if need_review:
        ws.append([])
        tip = f"⚠ 本报销金额已超过阈值，需高额审核。审核单号：{review_id or '待生成'}"
        ws.append([tip])
        ws.merge_cells(start_row=ws.max_row, start_column=1,
                       end_row=ws.max_row, end_column=5)
        ws.cell(row=ws.max_row, column=1).font = Font(bold=True, color="C00000")
        ws.cell(row=ws.max_row, column=1).alignment = _LEFT

    for col_letter, width in zip("ABCDE", [16, 14, 18, 18, 36]):
        ws.column_dimensions[col_letter].width = width
    ws.freeze_panes = ws.cell(row=header_row + 1, column=1)

    if invoices:
        _append_invoice_sheet(wb, invoices, total)

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _append_invoice_sheet(wb: Workbook, invoices: List[dict], reimburse_total: float) -> None:
    """发票明细工作表：序号 / 发票号 / 日期 / 销售方 / 小写金额 / 大写金额 / 源文件。"""
    ws = wb.create_sheet("发票明细")

    headers = ["序号", "发票号码", "开票日期", "销售方", "小写金额(元)", "大写金额", "源文件"]
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.font = _HEADER_FONT
        c.fill = _HEADER_FILL
        c.alignment = _CENTER
        c.border = _BORDER

    inv_total = 0.0
    for i, inv in enumerate(invoices, 1):
        amt = inv.get("amount")
        amt_val = float(amt) if amt is not None else None
        if amt_val is not None:
            inv_total += amt_val
            upper = digit_to_chinese_upper(amt_val)
        else:
            upper = "未识别"
        ws.append([
            i,
            inv.get("invoice_no") or "-",
            inv.get("date") or "-",
            inv.get("seller") or "-",
            amt_val if amt_val is not None else "-",
            upper,
            inv.get("filename") or "-",
        ])
        r = ws.max_row
        for col in range(1, len(headers) + 1):
            ws.cell(row=r, column=col).border = _BORDER
            ws.cell(row=r, column=col).alignment = _CENTER if col != 6 else _LEFT

    ws.append([])
    ws.append(["发票合计", "", "", "", round(inv_total, 2), digit_to_chinese_upper(inv_total), ""])
    tr = ws.max_row
    ws.merge_cells(start_row=tr, start_column=1, end_row=tr, end_column=4)
    for col in range(1, len(headers) + 1):
        c = ws.cell(row=tr, column=col)
        c.font = _TOTAL_FONT
        c.fill = _TOTAL_FILL
        c.border = _BORDER
        c.alignment = _CENTER

    # 交叉核对
    diff = round(inv_total - reimburse_total, 2)
    ws.append([])
    ws.append(["报销申请额", "", "", "", round(reimburse_total, 2), digit_to_chinese_upper(reimburse_total), ""])
    ws.append(["差额（发票 - 报销）", "", "", "", diff,
               digit_to_chinese_upper(abs(diff)) if diff != 0 else "人民币零元整",
               "✔ 发票 ≥ 报销" if diff >= 0 else "⚠ 发票 < 报销，请核查"])

    for col_letter, width in zip("ABCDEFG", [8, 22, 14, 30, 16, 34, 26]):
        ws.column_dimensions[col_letter].width = width
    ws.freeze_panes = "A2"
