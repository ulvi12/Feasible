"""Turn an uploaded spreadsheet (CSV, TSV or Excel) into a DataTable: a header row plus rows of text cells."""
from __future__ import annotations

import csv
import datetime as dt
import io

from modeling import DataTable

MAX_BYTES = 2_000_000
MAX_ROWS = 2000
MAX_COLS = 40


class DataFileError(ValueError):
    pass


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else f"{v:.10g}"
    if isinstance(v, (dt.datetime, dt.date)):
        return v.isoformat()
    return str(v).strip()


def _table(name: str, grid: list[list[str]]) -> DataTable:
    grid = [[_cell(c) for c in row] for row in grid]
    grid = [row for row in grid if any(c for c in row)]  # drop blank lines
    if not grid:
        raise DataFileError("The file has no data.")
    width = max(len(r) for r in grid)
    while width and not any(len(r) >= width and r[width - 1] for r in grid):
        width -= 1  # drop empty trailing columns
    header, body = grid[0][:width], [r[:width] + [""] * (width - len(r)) for r in grid[1:]]
    if width > MAX_COLS:
        raise DataFileError(f"The file has {width} columns; the limit is {MAX_COLS}.")
    if len(body) > MAX_ROWS:
        raise DataFileError(f"The file has {len(body)} rows; the limit is {MAX_ROWS}.")
    if not body:
        raise DataFileError("The file has a header row but no data rows.")
    seen: dict[str, int] = {}
    columns = []
    for i, h in enumerate(header):
        h = h or f"column_{i + 1}"
        seen[h] = seen.get(h, 0) + 1
        columns.append(h if seen[h] == 1 else f"{h}_{seen[h]}")
    return DataTable(name=name, columns=columns, rows=body)


def parse_upload(filename: str, data: bytes) -> DataTable:
    if len(data) > MAX_BYTES:
        raise DataFileError("The file is larger than 2 MB.")
    lower = filename.lower()
    if lower.endswith((".xlsx", ".xlsm")):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        except Exception as exc:  # corrupt or password-protected workbook
            raise DataFileError(f"This Excel file can't be read ({type(exc).__name__}).")
        for ws in wb.worksheets:
            grid = [list(r) for r in ws.iter_rows(values_only=True, max_row=MAX_ROWS + 50, max_col=MAX_COLS + 10)]
            if any(any(c not in (None, "") for c in r) for r in grid):
                return _table(filename, grid)
        raise DataFileError("The workbook has no data.")
    if lower.endswith((".csv", ".tsv", ".txt")):
        for enc in ("utf-8-sig", "cp1252"):
            try:
                text = data.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise DataFileError("The file's text encoding isn't recognized.")
        try:
            dialect = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|")
            delim = dialect.delimiter
        except csv.Error:
            delim = "\t" if lower.endswith(".tsv") else ","
        return _table(filename, list(csv.reader(io.StringIO(text), delimiter=delim)))
    raise DataFileError("Upload a .csv, .tsv or .xlsx file.")
