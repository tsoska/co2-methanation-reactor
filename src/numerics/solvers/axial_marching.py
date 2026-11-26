from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AxialMarchingGrid:
    length_m: float
    axial_cells: int

    @property
    def dz_m(self) -> float:
        return self.length_m / self.axial_cells


__all__ = ["AxialMarchingGrid"]
