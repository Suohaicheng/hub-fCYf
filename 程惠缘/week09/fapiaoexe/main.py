"""
发票报销小助手 —— 代码调用版 Agent。

与 API 版的区别：
  - 工具不再接收 FastAPI 的 UploadFile，而是接收【本地文件路径】，
    由工具内部自己 open() 读字节。因为 LLM 只能传字符串/数字，无法传文件对象。
  - 返回值不再是 download_url，而是真实的本地输出路径，方便桌面程序直接告诉用户。
"""

import json
import os
import sys
import uuid
from datetime import datetime
from typing import List, Optional

from dotenv import load_dotenv


def app_dir() -> str:
    """打包成 exe 时返回 exe 所在目录，否则返回脚本所在目录。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


# 显式从程序所在目录加载 .env，避免打包后工作目录不确定导致读不到配置
load_dotenv(os.path.join(app_dir(), ".env"))

from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

# 注意：main.py 作为脚本直接运行，必须用绝对包名，不能带前导点
from invoice_tools.amount_cn import digit_to_chinese_upper
from invoice_tools.excel_gen import build_reimburse_excel
from invoice_tools.invoice_parser import parse_invoices_batch, summarize
from invoice_tools.pdf_merge import count_pages, merge_two_per_page
from invoice_tools.workday import count_workdays_str, workday_detail


# ---------------------------------------------------------------------------
# 运行环境 / 配置
# ---------------------------------------------------------------------------
# 输出目录：环境变量优先；相对路径一律按「程序所在目录」解析，
# 否则从快捷方式/任务栏启动时（CWD 可能是 system32）输出会散落到别处。
_env_storage = (os.environ.get("INVOICE_STORAGE") or "").strip()
if _env_storage:
    STORAGE_DIR = _env_storage if os.path.isabs(_env_storage) else os.path.join(app_dir(), _env_storage)
else:
    STORAGE_DIR = os.path.join(app_dir(), "output")
STORAGE_DIR = os.path.abspath(STORAGE_DIR)
os.makedirs(STORAGE_DIR, exist_ok=True)

MAX_FILE_SIZE: int = int(os.environ.get("INVOICE_MAX_FILE_SIZE", 20 * 1024 * 1024))  # 20MB
MAX_FILE_COUNT: int = int(os.environ.get("INVOICE_MAX_FILE_COUNT", 50))
HIGH_AMOUNT_THRESHOLD: float = float(os.environ.get("INVOICE_HIGH_AMOUNT_THRESHOLD", 5000))


def _read_pdfs(file_paths: List[str]) -> tuple[List[bytes], List[str]]:
    """从本地路径读取 PDF 字节，并做数量 / 大小 / 存在性校验。"""
    if not file_paths:
        raise ValueError("未收到任何文件路径")
    if len(file_paths) > MAX_FILE_COUNT:
        raise ValueError(f"文件数量超过上限 {MAX_FILE_COUNT}")

    data_list: List[bytes] = []
    names: List[str] = []
    for p in file_paths:
        if not os.path.isfile(p):
            raise ValueError(f"文件不存在：{p}")
        size = os.path.getsize(p)
        if size > MAX_FILE_SIZE:
            raise ValueError(f"{os.path.basename(p)} 超过大小限制 {MAX_FILE_SIZE // 1024 // 1024}MB")
        if size == 0:
            raise ValueError(f"{os.path.basename(p)} 内容为空")
        with open(p, "rb") as fp:
            data_list.append(fp.read())
        names.append(os.path.basename(p))
    return data_list, names


def _save(data: bytes, prefix: str, ext: str) -> tuple[str, str]:
    """把字节落盘到 STORAGE_DIR，返回 (file_id, 绝对路径)。"""
    file_id = uuid.uuid4().hex[:12]
    filename = f"{prefix}_{file_id}.{ext}"
    path = os.path.join(STORAGE_DIR, filename)
    with open(path, "wb") as fp:
        fp.write(data)
    return file_id, path


# ---------------------------------------------------------------------------
# 工具集（供 Agent 调用，全部同步、参数均为字符串/数字/路径）
# ---------------------------------------------------------------------------
@tool
def api_current_date() -> dict:
    """
    获取当前系统的日期、时间与星期（无需任何参数）。

    何时调用：只要用户的话里出现「今天 / 现在 / 今年 / 本月 / 这个月 / 近三个月 /
    后四月 / 上个月 / 去年 / 最近」等相对时间表述，都必须先调用本工具拿到当前日期，
    再据此换算成具体的年月（形如 2026-08），严禁凭空假设当前时间。

    返回字段：
      date     : 当前日期，形如 '2026-09-27'
      time     : 当前时间，形如 '18:57:55'
      datetime : 完整日期时间，形如 '2026-09-27 18:57:55'
      year / month / day : 拆分的年、月、日（整数）
      weekday  : 中文星期，形如 '星期日'
    """
    now = datetime.now()
    weekday_cn = "一二三四五六日"[now.weekday()]
    return {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "year": now.year,
        "month": now.month,
        "day": now.day,
        "weekday": f"星期{weekday_cn}",
    }


@tool
def api_workday(month: str) -> dict:
    """
    查询【单个】月份的工作日天数（自动扣除周末与法定节假日，含调休上班日）。

    参数：
      month : 要查询的月份，格式必须为 'YYYY-MM'，例如 '2026-08'。

    返回字段：
      month    : 回显所查月份
      workdays : 该月工作日天数（整数）
      engine   : 本次实际使用的日历引擎：
                 'chinese_calendar' = 已按中国法定节假日计算，可信；
                 'weekday_only'     = 该年份未被节假日库覆盖，只按「周一到周五」估算
      warning  : 仅当 engine 为 weekday_only 时出现，必须原样转告用户

    重要：若返回值里带 warning，说明这是估算值，回答时必须明确告诉用户
    「该月节假日数据缺失，天数按周一到周五估算，可能与实际考勤不符」，
    不得把它当成确定数字使用。

    说明：若要一次查多个月并顺带按每日金额算小计，请改用 api_workday_batch。
    """
    try:
        days = count_workdays_str(month)
    except ValueError as e:
        raise ValueError(f"月份不合法：{e}。正确写法示例：'2026-08'")
    if days <= 0:
        raise ValueError(f"月份 {month} 计算出的工作日为 0，数据异常，请核对")
    info = workday_detail([month], 0)["detail"][0]
    out = {"month": month, "workdays": days, "engine": info["engine"]}
    if info.get("warning"):
        out["warning"] = info["warning"]
    return out


@tool
def api_workday_batch(months: str, daily_amount: float = 0) -> dict:
    """
    一次查询【多个】月份的工作日天数，并可按每日金额计算各月小计与总计。

    参数：
      months       : 多个月份，用英文逗号分隔，格式 'YYYY-MM,YYYY-MM'，
                     例如 '2026-08,2026-09'。
      daily_amount : 每日金额（如每日餐补标准），浮点数；填 0 表示只算天数不算金额。

    返回字段：
      detail : 每个月的明细（工作日天数、当月小计等）
      total  : 各月金额合计
      engine : 工作日计算所用的日历引擎

    说明：只查单个月份时用 api_workday 即可。
    """
    month_list = [m.strip() for m in months.split(",") if m.strip()]
    if not month_list:
        raise ValueError("months 解析后为空")
    return workday_detail(month_list, float(daily_amount or 0))


@tool
def api_merge2up(file_paths: List[str], draw_cut_line: bool = True) -> dict:
    """
    把多张本地 PDF 发票合并成「每页排两张」的 A4 PDF，方便打印后裁剪、粘贴到报销单上。

    ⚠️ 本工具**只做排版，不做金额识别**。要核对金额请用 api_invoice_check。
        （两者刻意分开：排版失败只是打不出来，金额算错会算错钱。）

    参数：
      file_paths    : PDF 文件在本地磁盘的路径列表（建议用绝对路径），
                      例如 ['D:/发票/1.pdf', 'D:/发票/2.pdf']。
      draw_cut_line : 是否在每页中线画一条裁剪虚线，默认 True。

    返回字段：
      output_path  : 合并后 PDF 的本地保存路径（务必告诉用户）
      page_count   : 合并后的 A4 页数（按实际页数统计，多页发票也算对）
      source_pages : 源文件总页数
      source_files : 参与合并的原始文件名
      size         : 输出字节数
    """
    data_list, names = _read_pdfs(file_paths)
    try:
        merged = merge_two_per_page(data_list, draw_cut_line=draw_cut_line)
    except Exception as e:
        raise RuntimeError(f"PDF 合并失败：{e}")

    src_pages = 0
    for i, data in enumerate(data_list):
        n = count_pages(data)
        if n <= 0:
            raise ValueError(f"第 {i + 1} 份 PDF 读不出页面：{names[i]}")
        src_pages += n

    real_pages = count_pages(merged)
    if real_pages <= 0:
        raise RuntimeError("合并结果读不出页面，请检查源文件是否加密或损坏")

    file_id, path = _save(merged, "merged", "pdf")
    return {
        "file_id": file_id,
        "output_path": path,
        "page_count": real_pages,
        "source_pages": src_pages,
        "source_files": names,
        "size": len(merged),
    }


@tool
def api_invoice_check(file_paths: List[str], reimburse_total: float = 0) -> dict:
    """
    核对发票金额：逐张抽取金额并汇总；可选与报销总额比对，提示「发票够不够报」。

    参数：
      file_paths      : 发票 PDF 的本地路径列表。
      reimburse_total : 报销申请总额（比如餐补合计 1290）。传 0 表示只汇总、不比对。

    返回字段：
      invoices      : 每张发票的明细（金额、金额是否可信、发票号、日期、销售方、问题）
      invoice_total : 已确认金额的合计（小写）
      invoice_total_upper : 合计的中文大写
      failed_count  : 金额未能确认的张数
      complete      : 是否所有发票金额都确认了（False 时不能拿合计当真）
      compare       : 给了 reimburse_total 时的比对结果
                      {reimburse, invoice, diff, enough, hint}
      warning       : 需要提醒用户的话

    说明：单张发票「金额不可信」时（比如发票上没有「价税合计/小写」字样，或大小写不一致），
    会在该张的 warnings 里说明，并且 complete 变成 False —— 这时不要把合计当成确定值。
    """
    data_list, names = _read_pdfs(file_paths)
    try:
        results = parse_invoices_batch(data_list, filenames=names)
    except Exception as e:
        raise RuntimeError(f"发票解析失败：{e}")

    invoices = []
    total = 0.0
    failed = 0
    for r in results:
        amt = r.get("amount")
        confident = bool(r.get("amount_confident"))
        ok = amt is not None and confident
        if ok:
            total += float(amt)
        else:
            failed += 1
        invoices.append({
            "filename": r.get("filename"),
            "amount": round(float(amt), 2) if amt is not None else None,
            "amount_confident": confident,
            "amount_source": r.get("amount_source") or "",
            "cn_amount": r.get("cn_amount"),
            "invoice_no": r.get("invoice_no"),
            "date": r.get("date"),
            "seller": r.get("seller"),
            "ok": ok,
            "warnings": r.get("warnings") or [],
        })

    total = round(total, 2)
    complete = failed == 0

    out = {
        "invoices": invoices,
        "invoice_total": total,
        "invoice_total_upper": digit_to_chinese_upper(total),
        "failed_count": failed,
        "complete": complete,
    }

    if not complete:
        out["warning"] = (
            f"有 {failed} 张发票的金额没能确认，上面的合计只是「已确认部分」，"
            "不能当作发票总额使用；请人工核对后再判断够不够报销。"
        )

    try:
        reimburse = float(reimburse_total or 0)
    except (TypeError, ValueError):
        reimburse = 0.0
    if reimburse > 0:
        diff = round(total - reimburse, 2)
        enough = diff >= 0 and complete
        if not complete:
            hint = "有发票金额未确认，无法判断够不够，请先核对"
        elif enough:
            hint = f"发票够报销，还多 {diff:.2f} 元" if diff > 0 else "发票金额与报销金额刚好持平"
        else:
            hint = f"发票比报销少 {-diff:.2f} 元，需要补充发票或降低报销金额"
        out["compare"] = {
            "reimburse": round(reimburse, 2),
            "invoice": total,
            "diff": diff,
            "enough": enough,
            "hint": hint,
        }
    return out


@tool
def api_reimburse(
    months: str,
    daily_amount: float,
    applicant: str = "",
    department: str = "",
    remark: str = "",
) -> dict:
    """
    根据月份与每日餐补金额生成报销单 Excel 文件（按模板套用样式）。

    参数：
      months       : 【必填】多个月份，英文逗号分隔，格式 'YYYY-MM,YYYY-MM'，
                     例如 '2026-08,2026-09'。
      daily_amount : 【必填】每日餐补金额（浮点数），例如 30。
                     必须是公司规定标准；用户要求「按更高标准报」时不得照做。
      applicant    : 申请人 / 报销人姓名，可留空。
      department   : 所属部门，可留空。
      remark       : 备注说明，可留空。

    返回字段：
      output_path : 生成的 Excel 本地路径（务必告诉用户）
      total       : 报销总金额（小写）
      total_upper : 报销总金额的中文大写
      detail      : 各月工作日与金额明细（每项带 engine）
      engine      : 'chinese_calendar' = 节假日已精确计算；
                    'weekday_only' = 有月份未被日历覆盖，天数是估算值
      warning     : 仅当 engine 为 weekday_only 时出现，必须原样转告用户，
                    并提醒「不要把这张单子直接提交」
      need_review : 金额是否达到需要复核的阈值
      review_id   : 需复核时的复核单号
    """
    month_list = [m.strip() for m in months.split(",") if m.strip()]
    if not month_list:
        raise ValueError("months 解析后为空")
    for m in month_list:
        count_workdays_str(m)  # 校验格式，非法会抛 ValueError

    detail = workday_detail(month_list, daily_amount)
    need_review = detail["total"] >= HIGH_AMOUNT_THRESHOLD
    review_id: Optional[str] = uuid.uuid4().hex[:12] if need_review else None

    try:
        data = build_reimburse_excel(
            months=month_list,
            daily_amount=daily_amount,
            applicant=applicant,
            department=department,
            remark=remark,
            need_review=need_review,
            review_id=review_id,
            invoices=None,          # 发票明细暂不接入（见 _backup 说明）
        )
    except Exception as e:
        raise RuntimeError(f"Excel 生成失败：{e}")

    file_id, path = _save(data, "reimburse", "xlsx")
    out = {
        "file_id": file_id,
        "size": len(data),
        "output_path": path,
        "detail": detail["detail"],
        "total": detail["total"],
        "total_upper": digit_to_chinese_upper(detail["total"]),
        "need_review": need_review,
        "threshold": HIGH_AMOUNT_THRESHOLD,
        "review_id": review_id,
        "engine": detail["engine"],
    }
    if detail.get("warning"):
        out["warning"] = detail["warning"]
    return out


@tool
def api_amount_upper(amount: float) -> dict:
    """
    把数字金额转换成人民币中文大写，用于快速校对金额。

    参数：
      amount : 要转换的数字金额（浮点数），例如 1234.5。

    返回字段：
      amount : 回显输入的数字金额
      upper  : 对应的中文大写，例如 '壹仟贰佰叁拾肆元伍角'
    """
    return {"amount": amount, "upper": digit_to_chinese_upper(amount)}


# ---------------------------------------------------------------------------
# 模型 & Agent
# ---------------------------------------------------------------------------
MODEL_NAME = (os.environ.get("MODEL_NAME") or "").strip() or "qwen3.8:latest"
MODEL_URL = (os.environ.get("MODEL_URL") or "").strip() or None  # 例如 http://localhost:11434
MODEL_API_KEY = (os.environ.get("MODEL_API_KEY") or "")

_llm_kwargs = {"model": MODEL_NAME, "temperature": 0}
if MODEL_URL:
    _llm_kwargs["base_url"] = MODEL_URL
if MODEL_API_KEY:
    _llm_kwargs["api_key"] = MODEL_API_KEY
llm = ChatOpenAI(**_llm_kwargs)

tools = [
    api_current_date,
    api_workday,
    api_workday_batch,
    api_merge2up,
    api_invoice_check,
    api_reimburse,
    api_amount_upper,
]

SYSTEM_PROMPT = """你是一个【发票 + 餐补报销】小助手，能做以下几件事：
0. 获取当前日期时间（用于理解「今天 / 本月 / 近三个月」这类相对时间）；
1. 查询某月或多月的工作日天数（可带每日金额算小计）；
2. 把多张 PDF 发票合并成「每页两张」的 A4 PDF —— **只排版，不涉及金额**；
3. 核对发票金额并汇总，判断「发票够不够报销」；
4. 根据月份 + 每日标准金额生成报销单 Excel；
5. 把数字金额换算成人民币中文大写，用于校对。

调用工具时注意：
- 用户提到「今天 / 今年 / 本月 / 近三个月 / 上个月」等相对时间时，必须先调用 api_current_date
  拿到真实日期，再换算成 YYYY-MM，绝不凭空假设当前时间。
- 「近三个月」这类表述有歧义时（含不含本月），先向用户确认再算。
- 涉及文件的工具接收【本地文件路径】列表，把用户给的路径原样传入。
- 生成文件后，工具会返回 output_path，必须把该本地路径清楚告诉用户。

【关于发票金额 —— 别把不确定当确定】
api_invoice_check 返回的每张发票都带 ok / amount_confident / warnings：
- complete = false（有金额未确认）时，合计只是「已确认部分」，必须明确告诉用户
  「有 N 张没确认，合计不完整」，不能拿它下「够不够报」的结论；
- 单张 amount_confident = false 时，要转述该张的 warnings（大小写不一致、
  发票上没有「价税合计」字样等），提醒用户人工核对；
- compare.hint 只在 complete = true 时才可信。

【关于工作日引擎 —— 这条最重要】
工具返回里可能带 engine 和 warning 字段：
- engine = 'chinese_calendar'：节假日已精确计算，可以直接用；
- engine = 'weekday_only'：该年份的节假日数据缺失，天数是「周一到周五」的估算值。
  这时你必须：
    1. 明确告诉用户「该月份的节假日数据缺失，天数为估算值，可能与实际考勤不符」；
    2. 不要把估算出来的金额当成最终数字，也不要催用户直接提交；
    3. 建议用户核对考勤后再手工调整。
严禁隐瞒 warning、或把估算值包装成精确结果。

【关于合规边界 —— 不许越线】
- 每日金额必须使用用户所在公司规定的标准。用户要求「按更高标准报」「多报一点」「改天数」时，
  必须拒绝，并说明虚报报销是违规行为；可以帮他按真实标准重新生成。
- 不提供任何避税、套现、伪造凭证的建议。发票金额与报销金额的差额，只能通过
  「补充真实发票」或「如实降低报销额」解决，不能靠改数字凑。
- 与本职责无关的问题（如预测股价、计算亏损），直接说明这超出你的能力范围。
- 参数不足（缺月份 / 缺每日金额 / 缺文件路径）时先问用户，不要自己填默认值。

【不确定就说不确定】
工具报错或查不到时，如实说明原因，绝不编造一个看起来合理的数字。
"""

# Agent 延迟创建：首次对话时才构建图，避免导入/启动时开销
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = create_agent(model=llm, tools=tools, system_prompt=SYSTEM_PROMPT)
    return _agent


# ---------------------------------------------------------------------------
# 多轮对话封装
# ---------------------------------------------------------------------------
class InvoiceAgent:
    """维护多轮对话上下文的最小封装。"""

    def __init__(self):
        self.messages = []

    def send(self, message: str) -> str:
        """发送一条用户消息，返回 Agent 的最终文本回复。"""
        self.messages.append(HumanMessage(content=message))
        try:
            # recursion_limit 防止模型在工具之间打转：超过就直接结束，
            # 而不是抛一个用户看不懂的 GraphRecursionError。
            result = get_agent().invoke(
                {"messages": self.messages},
                config={"recursion_limit": 12},
            )
        except Exception as e:
            # 打转 / 工具异常兜底：给一句人话，别把裸异常抛到界面上
            name = type(e).__name__
            if "Recursion" in name or "recursion" in str(e):
                raise RuntimeError("这个请求需要的步骤太多，我先停下。请把问题拆小一点再问一次。") from e
            raise
        self.messages = result["messages"]
        return self.messages[-1].content

    def clear(self):
        """清空对话历史，开始新会话。"""
        self.messages = []


# ---------------------------------------------------------------------------
# 命令行入口（无 GUI 时也能直接对话，方便调试）
# ---------------------------------------------------------------------------
def _cli():
    bot = InvoiceAgent()
    print("发票报销小助手已启动（输入 exit 退出，clear 清空上下文）")
    print(f"输出目录：{STORAGE_DIR}\n")
    while True:
        try:
            user = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user.lower() in {"exit", "quit"}:
            break
        if user.lower() == "clear":
            bot.clear()
            print("（上下文已清空）\n")
            continue
        try:
            reply = bot.send(user)
        except Exception as e:
            reply = f"[出错] {e}"
        print(f"助手 > {reply}\n")


if __name__ == "__main__":
    _cli()
