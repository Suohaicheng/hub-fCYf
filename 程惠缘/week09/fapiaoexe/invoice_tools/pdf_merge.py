"""
PDF 二合一排版模块。

功能：将 N 张发票 PDF 合并为 A4 页面，每页放置 2 张（上下排列），
方便一次性打印后沿中线裁剪粘贴。
"""

from __future__ import annotations

from io import BytesIO
from typing import List, Sequence

from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject

# A4 尺寸（点，1 pt = 1/72 inch）
A4_W: float = 595.28
A4_H: float = 841.89
HALF_H: float = A4_H / 2

# 缩放留白系数，避免贴边
_SCALE_MARGIN: float = 0.94


def _page_size(page) -> tuple[float, float]:
    box: RectangleObject = page.mediabox
    return float(box.width), float(box.height)


def _fit_scale(src_w: float, src_h: float, box_w: float, box_h: float) -> float:
    """等比缩放到目标框内。"""
    if src_w <= 0 or src_h <= 0:
        return 1.0
    return min(box_w / src_w, box_h / src_h) * _SCALE_MARGIN


def _make_ctm(src_w: float, src_h: float, box_w: float, box_h: float,
              target_x: float, target_y: float) -> Transformation:
    """计算把 src 页面等比缩放并居中到 (target_x, target_y, box_w, box_h) 区域的变换矩阵。"""
    scale = _fit_scale(src_w, src_h, box_w, box_h)
    scaled_w = src_w * scale
    scaled_h = src_h * scale
    dx = target_x + (box_w - scaled_w) / 2
    dy = target_y + (box_h - scaled_h) / 2
    return Transformation().scale(scale, scale).translate(dx, dy)


def merge_two_per_page(
    pdf_bytes_list: Sequence[bytes],
    draw_cut_line: bool = True,
) -> bytes:
    """
    参数：
      pdf_bytes_list : 每份 PDF 的原始字节
      draw_cut_line  : 是否在页面中线画一条裁剪虚线
    返回：
      合并后的 PDF 字节流
    """
    if not pdf_bytes_list:
        raise ValueError("pdf_bytes_list 为空")

    # 1. 抽取全部源页面
    src_pages = []
    for idx, data in enumerate(pdf_bytes_list):
        if not data:
            raise ValueError(f"第 {idx + 1} 份 PDF 内容为空")
        try:
            reader = PdfReader(BytesIO(data))
        except Exception as e:
            raise ValueError(f"第 {idx + 1} 份 PDF 解析失败: {e}") from e
        for p in reader.pages:
            src_pages.append(p)

    if not src_pages:
        raise ValueError("所有输入 PDF 中都没有可读取的页面")

    writer = PdfWriter()

    for i in range(0, len(src_pages), 2):
        blank = writer.add_blank_page(width=A4_W, height=A4_H)

        # 上半页
        top = src_pages[i]
        tw, th = _page_size(top)
        blank.merge_transformed_page(top, _make_ctm(tw, th, A4_W, HALF_H, 0, HALF_H))

        # 下半页
        if i + 1 < len(src_pages):
            bot = src_pages[i + 1]
            bw, bh = _page_size(bot)
            blank.merge_transformed_page(bot, _make_ctm(bw, bh, A4_W, HALF_H, 0, 0))

        if draw_cut_line:
            _draw_dashed_midline(blank)

    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def _draw_dashed_midline(page) -> None:
    """在页面中线画一条虚线，作为裁剪参考。

    通过向 /Contents 数组追加一个独立的间接 stream 对象实现，
    避免破坏 pypdf writer 的对象引用结构。
    """
    try:
        from pypdf.generic import ArrayObject, DecodedStreamObject, NameObject

        ops = (
            b"q\n"
            b"0.6 w\n"                    # 线宽
            b"[3 3] 0 d\n"                 # 虚线样式：3 on 3 off
            b"0.6 0.6 0.6 RG\n"            # 灰色
            + f"0 {HALF_H:.2f} m {A4_W:.2f} {HALF_H:.2f} l\n".encode("ascii")
            + b"S\n"
            b"Q\n"
        )

        stream = DecodedStreamObject()
        stream.set_data(ops)

        # 通过 writer 注册为间接对象
        writer = page.indirect_reference.pdf
        stream_ref = writer._add_object(stream)

        # 追加到 /Contents
        contents = page.get(NameObject("/Contents"))
        if contents is None:
            page[NameObject("/Contents")] = stream_ref
        else:
            contents_obj = contents.get_object()
            if isinstance(contents_obj, ArrayObject):
                contents_obj.append(stream_ref)
            else:
                # 单个 stream → 转为数组
                page[NameObject("/Contents")] = ArrayObject([contents, stream_ref])
    except Exception:
        # 画线失败不影响主流程
        pass


def count_pages(pdf_bytes: bytes) -> int:
    """数一份 PDF 有多少页（合并后用真实页数回报，不要拿文件数瞎猜）。"""
    try:
        return len(PdfReader(BytesIO(pdf_bytes)).pages)
    except Exception:
        return 0


def merge_files(paths: List[str], output_path: str, draw_cut_line: bool = True) -> str:
    """便捷函数：从磁盘路径读入并输出到磁盘，用于本地测试。"""
    data_list = []
    for p in paths:
        with open(p, "rb") as f:
            data_list.append(f.read())
    out = merge_two_per_page(data_list, draw_cut_line=draw_cut_line)
    with open(output_path, "wb") as f:
        f.write(out)
    return output_path
