from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any


class _AnsiStyle:
    RESET_ALL = "\033[0m"
    BRIGHT = "\033[1m"
    DIM = "\033[2m"


class _AnsiFore:
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"


Fore = _AnsiFore()
Style = _AnsiStyle()
_COLOR_ENABLED = True

try:
    from colorama import init as colorama_init

    colorama_init(autoreset=True)
except Exception:
    pass


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def format_console_line(*, level: str, section_depth: int, message: str, details: dict[str, Any] | None = None) -> str:
    indent = "  " * max(section_depth, 0)
    prefix_map = {
        "section_start": "[START]",
        "section_end": "[DONE]",
        "artifact": "[FILE]",
        "warning": "[WARN]",
        "error": "[FAIL]",
        "metric": "[DATA]",
        "info": "[INFO]",
    }
    color_map = {
        "section_start": Fore.CYAN + Style.BRIGHT,
        "section_end": Fore.GREEN + Style.BRIGHT,
        "artifact": Fore.MAGENTA + Style.BRIGHT,
        "warning": Fore.YELLOW + Style.BRIGHT,
        "error": Fore.RED + Style.BRIGHT,
        "metric": Fore.BLUE + Style.BRIGHT,
        "info": Fore.WHITE + Style.BRIGHT,
    }
    prefix = prefix_map.get(level, "[INFO]")
    color_prefix = color_map.get(level, Fore.WHITE + Style.BRIGHT)

    if _COLOR_ENABLED:
        prefix_text = f"{color_prefix}{prefix}{Style.RESET_ALL}"
        message_text = f"{Style.BRIGHT}{message}{Style.RESET_ALL}"
    else:
        prefix_text = prefix
        message_text = message

    if details:
        detail_chunks = []
        for key, value in details.items():
            key_text = f"{Style.DIM}{key}{Style.RESET_ALL}" if _COLOR_ENABLED else str(key)
            value_text = f"{Style.BRIGHT}{json_safe(value)}{Style.RESET_ALL}" if _COLOR_ENABLED else str(json_safe(value))
            detail_chunks.append(f"{key_text}={value_text}")
        details_text = " | ".join(detail_chunks)
        return f"{indent}{prefix_text} {message_text} | {details_text}"
    return f"{indent}{prefix_text} {message_text}"


def _parse_key_unit(key_text: str) -> tuple[str, str]:
    """Split a key like  'pressure [bar]'  into  ('pressure', 'bar').

    Keys without a bracketed suffix return  (key_text, '-').
    """
    if key_text.endswith("]") and "[" in key_text:
        left = key_text.rfind("[")
        if left > 0:
            candidate_unit     = key_text[left + 1 : -1].strip()
            candidate_property = key_text[:left].strip()
            if candidate_unit and candidate_property:
                return candidate_property, candidate_unit
    return key_text, "-"


def _render_value(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _plain_metric_rows(values: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return list of (property_name, unit, rendered_value) tuples."""
    rows: list[tuple[str, str, str]] = []
    for key, value in values.items():
        prop, unit = _parse_key_unit(str(key))
        rows.append((prop, unit, _render_value(value)))
    return rows


def _format_plain_table(
    indent: str,
    prefix: str,
    title: str,
    col_headers: tuple[str, ...],
    data_rows: list[tuple[str, ...]],
    max_value_width: int = 48,
) -> str:
    """Render a plain-text aligned table identical in style to the [MOL] progress table.

    All lines are prefixed with  ``{indent}{prefix}``  so they align naturally
    in the log stream alongside other solver output.

    Example output (prefix='[DATA]', indent='  '):

        [DATA] Reactor configuration
        [DATA]   --------------------------------------------------
        [DATA]     property             unit       value
        [DATA]   --------------------------------------------------
        [DATA]     pressure             bar        20.0
        [DATA]     temperature          K          550.0
        [DATA]   --------------------------------------------------
    """
    n_cols = len(col_headers)
    # Clamp the last (value) column to avoid very wide lines
    def clamp(cell: str, col_idx: int) -> str:
        if col_idx == n_cols - 1 and len(cell) > max_value_width:
            return cell[: max_value_width - 1] + "…"
        return cell

    clamped_rows = [
        tuple(clamp(str(cell), c) for c, cell in enumerate(row))
        for row in data_rows
    ]
    all_rows   = [col_headers] + clamped_rows
    col_widths = [max(len(str(row[c])) for row in all_rows) for c in range(n_cols)]

    def fmt_row(row: tuple[str, ...]) -> str:
        parts = []
        for c, cell in enumerate(row):
            w = col_widths[c]
            # left-align all columns
            parts.append(f"{cell:<{w}}")
        return "    " + "   ".join(parts).rstrip()

    sep_width = sum(col_widths) + 3 * (n_cols - 1) + 4
    sep       = "  " + "-" * sep_width
    hdr_line  = fmt_row(col_headers)

    lines: list[str] = []
    p = f"{indent}{prefix}"
    lines.append(f"{p} {title}")
    lines.append(f"{p} {sep}")
    lines.append(f"{p} {hdr_line}")
    lines.append(f"{p} {sep}")
    for row in clamped_rows:
        lines.append(f"{p} {fmt_row(row)}")
    lines.append(f"{p} {sep}")
    return "\n".join(lines)


def format_metric_table(*, section_depth: int, title: str, values: dict[str, Any]) -> str:
    """Render a flat property→value table using plain aligned text (no rich)."""
    safe_values = dict(json_safe(values or {}))
    indent      = "  " * max(section_depth, 0)
    rows        = _plain_metric_rows(safe_values)
    return _format_plain_table(
        indent      = indent,
        prefix      = "[DATA]",
        title       = title,
        col_headers = ("property", "unit", "value"),
        data_rows   = [tuple(r) for r in rows],
    )


def format_metric_sections_table(*, section_depth: int, title: str, sections: dict[str, dict[str, Any]]) -> str:
    """Render a category → {property→value} table using plain aligned text (no rich).

    Each category is introduced as a sub-header line; properties inside it are
    indented one extra level, exactly like the [MOL] solver output style.

    Example:

        [DATA] 2-D algorithm cases
        [DATA]   --------------------------------------------------
        [DATA]     category   property       unit   value
        [DATA]   --------------------------------------------------
        [DATA]     normal     algorithm mode  -     normal
        [DATA]                solver type     -     method_of_lines
        [DATA]     cinf       algorithm mode  -     cinf
        [DATA]                solver type     -     cinf_method_of_lines
        [DATA]   --------------------------------------------------
    """
    safe_sections = {
        str(k): dict(json_safe(v or {}))
        for k, v in (sections or {}).items()
    }
    indent = "  " * max(section_depth, 0)

    # Collect all rows:  (category_label, property, unit, value)
    data_rows: list[tuple[str, str, str, str]] = []
    for category, values in safe_sections.items():
        rows = _plain_metric_rows(values)
        for i, (prop, unit, val) in enumerate(rows):
            cat_label = category if i == 0 else ""
            data_rows.append((cat_label, prop, unit, val))

    return _format_plain_table(
        indent      = indent,
        prefix      = "[DATA]",
        title       = title,
        col_headers = ("category", "property", "unit", "value"),
        data_rows   = [tuple(r) for r in data_rows],
    )


__all__ = ["format_console_line", "format_metric_sections_table", "format_metric_table", "json_safe", "utc_timestamp"]
