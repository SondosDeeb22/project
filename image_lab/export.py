"""Excel (.xlsx) exports. Every tabular download in the app goes through to_xlsx()."""
from __future__ import annotations

import io
import re

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_HEAD_FILL = PatternFill("solid", fgColor="3A5C4A")
_MAX_WIDTH = 70


def plain(text: str) -> str:
    """Strip markdown / HTML so text reads cleanly in a cell."""
    text = re.sub(r"<sub>(.*?)</sub>", r"_\1", text)
    text = re.sub(r"<sup>(.*?)</sup>", r"^\1", text)
    text = re.sub(r"<[^>]+>", "", text).replace("&gt;", ">").replace("&lt;", "<")
    text = re.sub(r"^>\s*", "", text, flags=re.M)
    return text.replace("**", "").replace("*", "").strip()


def to_xlsx(sheets: dict[str, pd.DataFrame]) -> bytes:
    """One formatted worksheet per DataFrame: bold header, frozen first row, sized columns,
    wrapped long text. Numbers stay numbers; missing values stay empty."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = 8
                for cell in col:
                    v = cell.value
                    if isinstance(v, str):
                        if v.startswith("="):          # file names are untrusted: never a formula
                            cell.data_type = "s"
                        width = max(width, min(max((len(x) for x in v.split("\n")), default=0), _MAX_WIDTH))
                        cell.alignment = Alignment(wrap_text=True, vertical="top")
                    elif v is not None:
                        width = max(width, len(f"{v:.4f}") if isinstance(v, float) else len(str(v)))
                ws.column_dimensions[get_column_letter(col[0].column)].width = width + 3
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = _HEAD_FILL
                cell.alignment = Alignment(vertical="center")
    return buf.getvalue()
