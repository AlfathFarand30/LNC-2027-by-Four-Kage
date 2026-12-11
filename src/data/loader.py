"""Read-only helpers for loading source workbook worksheets."""

from pathlib import Path
from typing import Any

from openpyxl import load_workbook


def read_sheet(workbook_path: Path, sheet_name: str) -> list[list[Any]]:
    """Return non-empty worksheet rows as cell values without editing the workbook."""
    workbook_path = Path(workbook_path)
    if not workbook_path.is_file():
        raise FileNotFoundError(f"Source workbook not found: {workbook_path}")
    if workbook_path.stat().st_size == 0:
        raise ValueError(f"Source workbook is empty: {workbook_path}")

    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            raise KeyError(
                f"Worksheet {sheet_name!r} not found in {workbook_path.name}; "
                f"available worksheets: {workbook.sheetnames}"
            )
        worksheet = workbook[sheet_name]
        rows = [
            list(row)
            for row in worksheet.iter_rows(values_only=True)
            if any(value is not None for value in row)
        ]
    finally:
        workbook.close()

    if not rows:
        raise ValueError(f"Worksheet is empty: {workbook_path.name}/{sheet_name}")
    return rows


def workbook_worksheet_names(workbook_path: Path) -> list[str]:
    """Return worksheet names for an existing, non-empty workbook."""
    workbook_path = Path(workbook_path)
    if not workbook_path.is_file():
        raise FileNotFoundError(f"Source workbook not found: {workbook_path}")
    if workbook_path.stat().st_size == 0:
        raise ValueError(f"Source workbook is empty: {workbook_path}")

    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        return list(workbook.sheetnames)
    finally:
        workbook.close()