from __future__ import annotations

import numpy as np


def stable_smooth_floor(values: np.ndarray, floor: float, beta: float) -> np.ndarray:
	shifted = beta * (np.asarray(values, dtype=float) - floor)
	softplus = np.logaddexp(0.0, shifted)
	return floor + softplus / beta


def apply_floor(values: np.ndarray, floor: float, mode: str, beta: float) -> np.ndarray:
	if mode == "cinf":
		return stable_smooth_floor(values, floor, beta)
	if mode == "hard":
		return np.maximum(values, floor)
	raise ValueError("mode must be 'cinf' or 'hard'")


__all__ = ["apply_floor", "stable_smooth_floor"]
