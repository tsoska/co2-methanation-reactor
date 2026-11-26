from __future__ import annotations

import logging
import re
import sys
from pathlib import Path


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


class _StripAnsiFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        return _ANSI_ESCAPE_RE.sub("", text)


def configure_run_logger(log_path: Path, name: str = "full-methanation") -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    stream = sys.stdout
    try:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", write_through=True)
    except Exception:
        pass

    handlers = [
        logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        logging.StreamHandler(stream=stream),
    ]
    file_formatter = _StripAnsiFormatter("%(message)s")
    stream_formatter = logging.Formatter("%(message)s")
    handlers[0].setFormatter(file_formatter)
    handlers[1].setFormatter(stream_formatter)
    try:
        logging.basicConfig(
            level=logging.INFO,
            format="%(message)s",
            handlers=handlers,
            force=True,
        )
    except (TypeError, ValueError):
        root_logger = logging.getLogger()
        for existing in list(root_logger.handlers):
            root_logger.removeHandler(existing)
            existing.close()
        logging.basicConfig(
            level=logging.INFO,
            format="%(message)s",
            handlers=handlers,
        )
    return logging.getLogger(name)


__all__ = ["configure_run_logger"]
