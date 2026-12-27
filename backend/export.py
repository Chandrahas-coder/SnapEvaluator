"""Consolidated Excel export for extracted marksheets."""
from io import BytesIO

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

try:
    from .extractor import sort_fields
except ImportError:
    from extractor import sort_fields


def build_marksheet(records, fields=None):
    if not fields:
        all_keys = set()
        for r in records:
            all_keys.update((r.get("values") or {}).keys())
        fields = sort_fields(all_keys)

    headers = ["Roll Number"] + list(fields)

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Marksheet"
    sheet.append(headers)
    header_fill = PatternFill("solid", fgColor="111111")
    flag_fill = PatternFill("solid", fgColor="FFF3CD")
    absent_fill = PatternFill("solid", fgColor="F4F4F2")

    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    sheet.row_dimensions[1].height = 36

    for record in records:
        values = record.get("values") or {}
        flags = set(record.get("flags") or [])
        is_absent = bool(record.get("absent"))
        row = [record.get("roll_number") or ""]
        for field in fields:
            val = values.get(field)
            row.append(None if val in (None, "") else val)
        sheet.append(row)
        cur_row = sheet.max_row
        if is_absent:
            for cell in sheet[cur_row]:
                cell.fill = absent_fill
        elif flags:
            for col_idx, field in enumerate(fields, start=2):
                if field in flags:
                    sheet.cell(cur_row, col_idx).fill = flag_fill

    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    for index, header in enumerate(headers, start=1):
        sheet.column_dimensions[get_column_letter(index)].width = max(12, min(22, len(header) + 4))
        sheet.column_dimensions[get_column_letter(index)].alignment = Alignment(horizontal="center")

    output = BytesIO()
    workbook.save(output)
    output.seek(0)
    return output
