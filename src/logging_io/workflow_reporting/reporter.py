from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from .models import WorkflowArtifact, WorkflowEvent
from .utils import format_console_line, format_metric_sections_table, format_metric_table, json_safe, utc_timestamp


class WorkflowRunReporter:
    def __init__(
        self,
        *,
        logger: logging.Logger,
        event_log_path: Path,
        summary_path: Path,
    ) -> None:
        self._logger = logger
        self._event_log_path = event_log_path
        self._summary_path = summary_path
        self._section_depth = 0
        self._events: list[WorkflowEvent] = []
        self._artifacts: list[WorkflowArtifact] = []
        self._started_at = utc_timestamp()
        self._finished_at: str | None = None

        self._event_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._summary_path.parent.mkdir(parents=True, exist_ok=True)
        self._event_log_path.write_text("", encoding="utf-8")

    def info(self, message: str, **details: Any) -> None:
        self._emit(level="info", event_type="message", message=message, details=details)

    def warning(self, message: str, **details: Any) -> None:
        self._emit(level="warning", event_type="warning", message=message, details=details)

    def error(self, message: str, **details: Any) -> None:
        self._emit(level="error", event_type="error", message=message, details=details)

    def metric_group(self, title: str, values: Mapping[str, Any]) -> None:
        self._emit(level="metric", event_type="metric", message=title, details=dict(values))

    def metric_sections(self, title: str, sections: Mapping[str, Mapping[str, Any]]) -> None:
        normalized = {str(name): dict(values) for name, values in sections.items()}
        self._emit(level="metric", event_type="metric_sections", message=title, details=normalized)

    def artifact(self, *, name: str, path: Path, category: str, description: str = "") -> None:
        artifact = WorkflowArtifact(
            name=name,
            path=str(path),
            category=category,
            description=description,
        )
        self._artifacts.append(artifact)
        self._emit(
            level="artifact",
            event_type="artifact",
            message=name,
            details={"category": category, "path": str(path), "description": description},
        )

    @contextmanager
    def section(self, title: str, **details: Any) -> Iterator[None]:
        self._emit(level="section_start", event_type="section_start", message=title, details=details)
        self._section_depth += 1
        try:
            yield
        except Exception as exc:
            self._section_depth = max(self._section_depth - 1, 0)
            self._emit(
                level="error",
                event_type="section_error",
                message=f"{title} failed",
                details={"error": str(exc)},
            )
            raise
        else:
            self._section_depth = max(self._section_depth - 1, 0)
            self._emit(level="section_end", event_type="section_end", message=title, details={})

    def finalize(self, *, metadata: dict[str, Any] | None = None) -> None:
        self._finished_at = utc_timestamp()
        payload = {
            "started_at": self._started_at,
            "finished_at": self._finished_at,
            "event_count": len(self._events),
            "artifacts": [artifact.to_dict() for artifact in self._artifacts],
            "metadata": json_safe(metadata or {}),
        }
        with self._summary_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _emit(self, *, level: str, event_type: str, message: str, details: Mapping[str, Any] | None) -> None:
        safe_details = dict(json_safe(details or {}))
        event = WorkflowEvent(
            timestamp=utc_timestamp(),
            level=level,
            event_type=event_type,
            section_depth=self._section_depth,
            message=message,
            details=safe_details,
        )
        self._events.append(event)
        if level == "metric" and event_type == "metric_sections":
            line = format_metric_sections_table(section_depth=self._section_depth, title=message, sections=safe_details)
        elif level == "metric":
            line = format_metric_table(section_depth=self._section_depth, title=message, values=safe_details)
        else:
            line = format_console_line(level=level, section_depth=self._section_depth, message=message, details=safe_details)
        self._logger.info(line)
        with self._event_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")


__all__ = ["WorkflowRunReporter"]
