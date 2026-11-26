from __future__ import annotations

import numpy as np


def relative_difference(reference, candidate, floor: float = 1e-30):
    reference_array = np.asarray(reference, dtype=float)
    candidate_array = np.asarray(candidate, dtype=float)
    return np.abs(candidate_array - reference_array) / np.maximum(np.abs(reference_array), floor)


def min_max_summary(values) -> dict[str, float]:
    data = np.asarray(values, dtype=float)
    return {"min": float(np.min(data)), "max": float(np.max(data))}


__all__ = ["relative_difference", "min_max_summary"]
