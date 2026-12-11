"""Data loading and raw workbook inspection utilities for the fleet finance project."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Dict, Tuple

import openpyxl
import pandas as pd

from .config import RAW_COLUMNS_ORDER, RAW_EXCEL_PATH, RAW_SHEET_NAME


def inspect_workbook(excel_path: Path | str = RAW_EXCEL_PATH) -> Dict[str, Any]:
    """Inspect sheet names, about narrative, and physical vs populated row counts."""
    excel_path = Path(excel_path)
    wb = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
    sheet_names = list(wb.sheetnames)

    about_text = ""
    if "about" in wb.sheetnames:
        ws_about = wb["about"]
        chunks = []
        for row in ws_about.iter_rows(values_only=True):
            for val in row:
                if val is not None and str(val).strip():
                    chunks.append(str(val).strip())
        about_text = "\n\n".join(chunks)

    ws = wb[RAW_SHEET_NAME]
    total_physical_rows = 0
    populated_rows = 0
    empty_trailing_rows = 0
    header = None
    for idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
        total_physical_rows += 1
        if idx == 1:
            header = [str(c).strip() if c is not None else "" for c in row]
            continue
        if any(v is not None and str(v).strip() != "" for v in row):
            populated_rows += 1
        else:
            empty_trailing_rows += 1

    wb.close()
    return {
        "file_path": str(excel_path),
        "sheet_names": sheet_names,
        "about_text": about_text,
        "header": header,
        "total_physical_rows": total_physical_rows,
        "populated_data_rows": populated_rows,
        "empty_trailing_rows": empty_trailing_rows,
    }


def _serialize_raw_cell(val: Any) -> Any:
    """Keep exact raw representation (including Excel datetimes as ISO strings and empty strings)."""
    if isinstance(val, (dt.datetime, dt.date)):
        if isinstance(val, dt.datetime):
            return val.strftime("%Y-%m-%d %H:%M:%S")
        return val.strftime("%Y-%m-%d")
    return val


def load_raw_truck_finance(
    excel_path: Path | str = RAW_EXCEL_PATH,
    sheet_name: str = RAW_SHEET_NAME,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load `truck_finance` sheet preserving raw values, exact Excel row numbers, and metadata.

    Strips completely blank trailing XML rows and assigns a deterministic surrogate primary key
    `record_uid` (`TF_0001`..`TF_0968`) because raw `id` is not globally unique (`1536`, `1537`).
    """
    excel_path = Path(excel_path)
    wb = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
    if sheet_name not in wb.sheetnames:
        wb.close()
        raise ValueError(f"Expected sheet '{sheet_name}' in {excel_path}, found {wb.sheetnames}")

    ws = wb[sheet_name]
    rows_iter = ws.iter_rows(values_only=True)
    raw_header = next(rows_iter)
    headers = [str(c).strip() for c in raw_header]

    records = []
    empty_rows_count = 0
    total_scanned = 0
    for excel_row_num, row in enumerate(rows_iter, start=2):
        total_scanned += 1
        # Check if row has at least one non-empty value
        if not any(v is not None and str(v).strip() != "" for v in row):
            empty_rows_count += 1
            continue
        rec = {
            headers[i]: _serialize_raw_cell(row[i]) if i < len(row) else None
            for i in range(len(headers))
        }
        rec["excel_row_num"] = excel_row_num
        records.append(rec)

    wb.close()

    df = pd.DataFrame(records)
    # Assign deterministic 1:1 surrogate key before any filtering/sorting
    df.insert(0, "record_uid", [f"TF_{i:04d}" for i in range(1, len(df) + 1)])

    # Ensure expected column ordering
    ordered_cols = ["record_uid", "excel_row_num"] + [c for c in RAW_COLUMNS_ORDER if c in df.columns]
    extra_cols = [c for c in df.columns if c not in ordered_cols]
    df = df[ordered_cols + extra_cols]

    metadata = {
        "source_file": str(excel_path),
        "sheet_name": sheet_name,
        "total_scanned_data_rows": total_scanned,
        "valid_records_loaded": len(df),
        "blank_rows_dropped": empty_rows_count,
        "raw_columns": headers,
    }
    return df, metadata


def standardize_external_records(df_input: pd.DataFrame) -> pd.DataFrame:
    """Standardize an arbitrary input DataFrame (e.g., future records) to match raw loader schema."""
    df = df_input.copy()
    for col in RAW_COLUMNS_ORDER:
        if col not in df.columns:
            df[col] = None
    if "record_uid" not in df.columns:
        df.insert(0, "record_uid", [f"NEW_{i:04d}" for i in range(1, len(df) + 1)])
    if "excel_row_num" not in df.columns:
        df.insert(1, "excel_row_num", list(range(1, len(df) + 1)))
    return df
