from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RobinBoundaryCondition:
    coefficient: float
    value: float


@dataclass(frozen=True)
class SymmetryBoundaryCondition:
    location: str = "axis"


__all__ = ["RobinBoundaryCondition", "SymmetryBoundaryCondition"]
