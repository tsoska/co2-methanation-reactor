from __future__ import annotations

from enum import Enum


class RadialDiscretizationMethod(str, Enum):
    FVM = "fvm"
    FEM = "fem"


def normalize_radial_discretization(method: str | RadialDiscretizationMethod) -> RadialDiscretizationMethod:
    try:
        return RadialDiscretizationMethod(str(method).lower())
    except ValueError as exc:
        raise ValueError("radial discretization must be 'fvm' or 'fem'") from exc


__all__ = ["RadialDiscretizationMethod", "normalize_radial_discretization"]
