from __future__ import annotations

import numpy as np


class AlgoModeOpsMixin:
    def is_cinf(self) -> bool:
        return self.inputs.grid.algorithm_mode == "cinf"

    def concentration_floor_beta(self) -> float:
        return self._concentration_floor_beta_cached

    def smooth_max(self, left, right, beta: float | None = None):
        if not self.is_cinf():
            return np.maximum(left, right)
        beta_value = 1.0 if beta is None else beta
        left_arr = np.nan_to_num(np.asarray(left, dtype=float), nan=0.0, posinf=1.0e150, neginf=-1.0e150)
        right_arr = np.nan_to_num(np.asarray(right, dtype=float), nan=0.0, posinf=1.0e150, neginf=-1.0e150)
        return right_arr + np.logaddexp(0.0, beta_value * (left_arr - right_arr)) / beta_value

    def smooth_min(self, left, right, beta: float | None = None):
        if not self.is_cinf():
            return np.minimum(left, right)
        return -self.smooth_max(-np.asarray(left), -np.asarray(right), beta=beta)

    def smooth_select(self, condition_value, then_value, else_value, steepness: float | None = None):
        if not self.is_cinf():
            return np.where(np.asarray(condition_value) > 0.0, then_value, else_value)
        slope = 20.0 if steepness is None else steepness
        condition = np.nan_to_num(np.asarray(condition_value, dtype=float), nan=0.0, posinf=1.0e150, neginf=-1.0e150)
        gate = 0.5 * (1.0 + np.tanh(0.5 * slope * condition))
        return gate * then_value + (1.0 - gate) * else_value

    def smooth_clip(self, values, lower=None, upper=None, beta: float | None = None):
        result = values
        if lower is not None:
            result = self.smooth_max(result, lower, beta=beta)
        if upper is not None:
            result = self.smooth_min(result, upper, beta=beta)
        return result

    def floor_value(self, values, floor: float, beta: float | None = None):
        if not self.is_cinf():
            return np.maximum(values, floor)
        beta_value = 1.0 if beta is None else beta
        values_arr = np.nan_to_num(np.asarray(values, dtype=float), nan=floor, posinf=1.0e150, neginf=-1.0e150)
        shifted = beta_value * (values_arr - floor)
        return floor + np.logaddexp(0.0, shifted) / beta_value

    def floor_concentration(self, values):
        return self.floor_value(
            values,
            self.inputs.grid.concentration_floor_mol_per_m3,
            beta=self.concentration_floor_beta(),
        )

    def safe_denominator(self, denominator, floor: float = 1e-30, beta: float | None = None):
        return self.floor_value(denominator, floor=floor, beta=beta)

    def safe_divide(self, numerator, denominator, floor: float = 1e-30, beta: float | None = None):
        return numerator / self.safe_denominator(denominator, floor=floor, beta=beta)


__all__ = ["AlgoModeOpsMixin"]
