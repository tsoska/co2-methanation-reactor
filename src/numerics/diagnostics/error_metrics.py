from __future__ import annotations

import numpy as np


def absolute_error(actual, predicted):
    return np.abs(np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float))


def relative_error(actual, predicted, floor: float = 1e-14):
    actual_array = np.asarray(actual, dtype=float)
    return absolute_error(actual_array, predicted) / np.maximum(np.abs(actual_array), floor)


__all__ = ["absolute_error", "relative_error"]
