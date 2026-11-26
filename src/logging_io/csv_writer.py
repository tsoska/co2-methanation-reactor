from __future__ import annotations

import csv
from pathlib import Path


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    fieldnames: list[str] = []
    seen_fields: set[str] = set()
    for row in rows:
        for key in row.keys():
            key_str = str(key)
            if key_str not in seen_fields:
                seen_fields.add(key_str)
                fieldnames.append(key_str)

    normalized_rows: list[dict[str, object]] = []
    for row in rows:
        normalized_rows.append({str(key): value for key, value in row.items()})

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(normalized_rows)


__all__ = ["write_csv"]
