from __future__ import annotations

from .run_1d_case import run_full_1d_case
from .run_2d_case import run_full_2d_case


def run_full_1d_2d_comparison(params, length_m: float, diameter_m: float, Nz: int, Nr: int, algorithm_mode: str, method: str, radial_discretization: str = "fvm"):
    return {
        "full_2d": run_full_2d_case(params, length_m, diameter_m, Nz, Nr, algorithm_mode, radial_discretization),
        "full_1d": run_full_1d_case(params, length_m, diameter_m, method),
    }


__all__ = ["run_full_1d_2d_comparison"]
