"""
发票报销工具服务包。

对外能力：
- workday.count_workdays     : 工作日计算
- pdf_merge.merge_two_per_page : 多张 PDF 合并为「每页两张」的 A4 PDF
- excel_gen.build_reimburse_excel : 生成报销 Excel
"""

__version__ = "1.0.0"
__all__ = ["workday", "pdf_merge", "excel_gen"]
