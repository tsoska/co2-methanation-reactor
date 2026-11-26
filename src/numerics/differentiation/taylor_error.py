from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .high_order_derivatives import evaluate_taylor


@dataclass(frozen=True)
class TaylorValidationPoint:
    point: np.ndarray
    actual: np.ndarray
    approximations_by_order: dict[int, np.ndarray]
    absolute_error_by_order: dict[int, np.ndarray]
    relative_error_by_order: dict[int, np.ndarray]


def validate_taylor_at_points(
    fun: Callable,
    tensors,
    expansion_origin,
    evaluation_points: Sequence[Sequence[float]],
    orders: Sequence[int],
    relative_floor: float = 1e-14,
) -> list[TaylorValidationPoint]:
    rows: list[TaylorValidationPoint] = []
    for point in evaluation_points:
        point_array = np.asarray(point, dtype=float)
        actual = np.asarray(fun(point_array), dtype=float)
        approximations = {}
        absolute_errors = {}
        relative_errors = {}
        for order in orders:
            approx = np.asarray(evaluate_taylor(tensors, expansion_origin, point_array, int(order)), dtype=float)
            approximations[int(order)] = approx
            absolute = np.abs(approx - actual)
            absolute_errors[int(order)] = absolute
            relative_errors[int(order)] = absolute / np.maximum(np.abs(actual), relative_floor)
        rows.append(
            TaylorValidationPoint(
                point=point_array,
                actual=actual,
                approximations_by_order=approximations,
                absolute_error_by_order=absolute_errors,
                relative_error_by_order=relative_errors,
            )
        )
    return rows


def taylor_validation_rows(validations: Sequence[TaylorValidationPoint], output_names: Sequence[str], variable_names: Sequence[str]) -> list[dict]:
    rows = []
    for validation in validations:
        for output_index, output_name in enumerate(output_names):
            for order, approximation in validation.approximations_by_order.items():
                row = {
                    "output": output_name,
                    "taylor_order": int(order),
                    "actual_model_value": float(validation.actual[output_index]),
                    "taylor_approximation": float(approximation[output_index]),
                    "absolute_error": float(validation.absolute_error_by_order[order][output_index]),
                    "relative_error": float(validation.relative_error_by_order[order][output_index]),
                }
                for dim_index, variable_name in enumerate(variable_names):
                    row[variable_name] = float(validation.point[dim_index])
                rows.append(row)
    return rows


__all__ = ["TaylorValidationPoint", "validate_taylor_at_points", "taylor_validation_rows"]