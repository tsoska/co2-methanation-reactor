from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GeometricInputs:
    L_m: float
    D_m: float


@dataclass(frozen=True)
class OperationalInputs:
    order: int = 3
    space: str = "physical"
    derivative_method: str = "jax"
    algorithm_mode: str = "normal"
    hL: float = 0.02
    hD: float = 0.0005


@dataclass(frozen=True)
class GridInputs:
    Nz: int = 8
    Nr: int = 4
    peak_tau: float = 3.0


@dataclass(frozen=True)
class ReactorExperimentInputs:
    geometry: GeometricInputs
    operation: OperationalInputs
    grid: GridInputs


@dataclass(frozen=True)
class ReactorSummary:
    X: float
    T_peak_smooth_K: float
    Tmean_out_K: float
    Pout_bar: float
    algorithm_mode: str


@dataclass(frozen=True)
class ReactorFieldOutput:
    summary: ReactorSummary
    z_m: Any
    r_m: Any
    C_field: Any
    T_field: Any
    X_field: Any
    Cmean_profile: Any
    X_profile: Any
    Tmean_profile: Any
    P_profile_bar: Any
    T_axial_integral: Any
    C_axial_integral: Any
    X_axial_integral: Any
    P_axial_integral: Any
