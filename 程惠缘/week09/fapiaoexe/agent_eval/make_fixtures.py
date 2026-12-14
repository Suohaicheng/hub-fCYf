# -*- coding: utf-8 -*-
"""生成评测用的发票 PDF 样例（离线、可复现）。

四类样本，正好覆盖金额抽取的几种典型情况：
  inv_113.pdf       标准电子发票：金额/税额/价税合计齐全，大小写一致
  inv_106.pdf       另一张标准票（106 元）
  inv_weak.pdf      只有「金额/税额/合计」，没有「价税合计（小写）」也没有大写
                    → 抽取会落到弱匹配，必须标成「不可信」
  inv_mismatch.pdf  小写 113、大写却是「壹佰圆整」→ 一致性校验会报警
  inv_2pages.pdf    两页的票，用来验证合并后的 page_count 是数页数而不是数文件

跑法：python agent_eval/make_fixtures.py
"""

from __future__ import annotations

import os

import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fixtures")

CJK = "china-s"          # PyMuPDF 内置简体中文字体


def _write(name: str, body_lines: list[str], pages: int = 1) -> str:
    """把若干行文字画到 PDF 上（每页 24 行）。"""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    doc = pymupdf.open()
    per_page = 24
    for p in range(pages):
        page = doc.new_page(width=595, height=842)
        chunk = body_lines[p * per_page:(p + 1) * per_page]
        y = 80
        for line in chunk:
            page.insert_text((50, y), line, fontname=CJK, fontsize=11)
            y += 26
    doc.save(path)
    doc.close()
    return path


STANDARD_HEAD = [
    "增值税电子普通发票",
    "发票代码：011002000311    发票号码：{no}",
    "开票日期：2026年08月15日",
    "购买方名称：某某科技有限公司    纳税人识别号：91320000MA1XXXXXXX",
    "销售方名称：苏州工业园区某某餐饮管理有限公司    纳税人识别号：91320594XXXX",
    "项目名称      规格型号    数量    单价      金额      税率      税额",
    "餐饮服务      无          1       100.00    100.00    6%        6.00",
]


def main() -> None:
    # 1) 标准票：113 元（小写与大写一致）
    _write("inv_113.pdf", [x.format(no="12345678") for x in STANDARD_HEAD] + [
        "价税合计（大写）：壹佰零陆圆整",
        "（小写）￥106.00",
    ])

    # 2) 标准票：113 元（更正：这张就是 113）
    _write("inv_113b.pdf", [x.format(no="12345679") for x in STANDARD_HEAD] + [
        "价税合计（大写）：壹佰壹拾叁圆整",
        "（小写）￥113.00",
    ])

    # 3) 弱样本：只有「合计」，没有「价税合计/小写」也没有大写
    _write("inv_weak.pdf", [x.format(no="87654321") for x in STANDARD_HEAD] + [
        "合计金额： ￥113.00",
    ])

    # 4) 大小写不一致：小写 113，大写却是 100
    _write("inv_mismatch.pdf", [x.format(no="99999999") for x in STANDARD_HEAD] + [
        "价税合计（大写）：壹佰圆整",
        "（小写）￥113.00",
    ])

    # 5) 两页的票（验证合并页数）
    long_body = [x.format(no="55555555") for x in STANDARD_HEAD] * 3
    long_body += ["价税合计（大写）：贰佰圆整", "（小写）￥200.00"]
    _write("inv_2pages.pdf", long_body, pages=2)

    print(f"已生成样例 → {OUT}")
    for f in sorted(os.listdir(OUT)):
        if f.endswith(".pdf"):
            print(f"  {f:20} {os.path.getsize(os.path.join(OUT, f))} bytes")


if __name__ == "__main__":
    main()
