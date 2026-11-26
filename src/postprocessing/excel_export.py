"""Reliable Excel exports for scientific output (numeric cells, no locale parsing).

Values are copied from the same computed arrays as the CSV/NPZ files. No model
physics or FVM equations are evaluated in this utility.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def _cell_value(value):
    """Store actual Excel numbers; never write decimal points as text."""
    if value is None:
        return None
    if isinstance(value, (np.integer, int)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError('Excel export received nonfinite numeric data')
        return number
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value)
    # Prevent strings from being interpreted as formulas when opening the workbook.
    return "'" + text if text.startswith(('=', '+', '-', '@')) else text


def write_numeric_workbook(path, sheets):
    """Write {worksheet_name: {column_name: 1D-values}} as genuine numeric XLSX.

    Freeze header row, add filter, and make columns readable. Float precision
    is retained in stored cell values; formatting only changes presentation.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not sheets:
        raise ValueError('At least one worksheet is required')
    wb = Workbook()
    wb.remove(wb.active)
    for title, columns in sheets.items():
        if not columns:
            raise ValueError(f'Worksheet {title!r} has no data columns')
        ws = wb.create_sheet(title=title)
        names = list(columns)
        data = [list(np.asarray(columns[key], dtype=object).ravel()) for key in names]
        lengths = {len(v) for v in data}
        if len(lengths) != 1:
            raise ValueError(f'Worksheet {title!r} has mismatched column lengths')
        ws.append(names)
        for row_values in zip(*data):
            ws.append([_cell_value(v) for v in row_values])
        for cell in ws[1]:
            cell.font = Font(color='FFFFFF', bold=True)
            cell.fill = PatternFill(patternType='solid', fgColor='1F4E78')
            cell.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[1].height = 28
        ws.freeze_panes = 'A2'
        ws.auto_filter.ref = ws.dimensions
        for col_idx, name in enumerate(names, 1):
            letter = get_column_letter(col_idx)
            ws.column_dimensions[letter].width = max(17, min(39, len(name)+3))
            sci = any(word in name.lower() for word in ('defect', 'residual', 'atol', 'rtol'))
            number_format = '0.000E+00' if sci else '0.00000000'
            for col in ws.iter_cols(min_col=col_idx, max_col=col_idx, min_row=2):
                for cell in col:
                    if cell.data_type == 'n':
                        cell.number_format = number_format
    wb.save(output)
    return output


def write_csv_workbook(path, *, worksheet='Convergence'):
    """Read an existing ASCII CSV from the solver and export numeric XLSX."""
    csv_path = Path(path)
    with csv_path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f'CSV has no numerical rows: {csv_path}')
    columns = {key: [] for key in rows[0]}
    textual = {'study', 'level', 'case_id'}
    for row in rows:
        for name, value in row.items():
            if value is None or value == '':
                converted = None
            elif name in textual:
                converted = value
            else:
                try:
                    converted = float(value)
                except ValueError:
                    converted = value
            columns[name].append(converted)
    return write_numeric_workbook(csv_path.with_suffix('.xlsx'), {worksheet: columns})


def archive_old_csv_files(directory, names):
    """Move only known auto-generated legacy CSV outputs out of the Excel view.

    Never delete prior output files: a user may have edited them. Re-running
    this function is safe, and collisions get distinct archive names.
    """
    folder = Path(directory)
    archived = []
    for name in names:
        source = folder / name
        if not source.is_file():
            continue
        destination_dir = folder / 'legacy_csv'
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / source.name
        suffix = 1
        while destination.exists():
            destination = destination_dir / f'{source.stem}_{suffix}{source.suffix}'
            suffix += 1
        source.replace(destination)
        archived.append(destination)
    return archived
