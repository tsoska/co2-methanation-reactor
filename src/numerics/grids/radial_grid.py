from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RadialGrid:
	cell_centers: np.ndarray
	edges: np.ndarray
	cell_width: float
	area_weights: np.ndarray

	@classmethod
	def unit_interval(cls, cells: int, radius_m: float) -> "RadialGrid":
		cell_width = 1.0 / cells
		centers_eta = (np.arange(cells, dtype=float) + 0.5) * cell_width
		edges = np.linspace(0.0, radius_m, cells + 1)
		weights = 2.0 * centers_eta * cell_width
		return cls(
			cell_centers=centers_eta * radius_m,
			edges=edges,
			cell_width=cell_width,
			area_weights=weights,
		)

	@classmethod
	def wall_stretched(cls, cells: int, radius_m: float, power: float = 1.0) -> "RadialGrid":
		"""Conservative annular FV grid graded towards the cylindrical wall.

		Faces: r/R = 1 - (1 - j/N)**power.  Power=1 reproduces
		the historical uniform grid exactly.  Cell centers are geometric
		midpoints between physical faces (NOT volume centroids); the annular
		integration weights remain exact.
		"""
		if (not isinstance(cells, (int, np.integer)) or cells < 1 or
				not np.isfinite(radius_m) or radius_m <= 0 or
				not np.isfinite(power) or not 1 <= power <= 4):
			raise ValueError("Need cells>=1, radius>0 and 1<=wall stretch power<=4")
		if power == 1.0:
			return cls.unit_interval(int(cells), float(radius_m))
		j = np.arange(cells + 1, dtype=float) / cells
		edges = float(radius_m) * (1.0 - (1.0 - j)**power)
		if not np.all(np.diff(edges) > 0):
			raise ValueError("Radial faces must be strictly increasing")
		centers = 0.5 * (edges[1:] + edges[:-1])
		weights = np.diff(edges**2) / float(radius_m)**2
		return cls(cell_centers=centers, edges=edges,
		           cell_width=1.0 / cells, area_weights=weights)

	@classmethod
	def graded(cls, cells, radius_m, mode="uniform", power=1.5):
		"""Annular FV faces; midpoint unknowns, exact cylindrical weights.

		axis: x**p; wall: 1-(1-x)**p; both: symmetric piecewise power.
		The both mapping has continuous first derivative at x=1/2.
		cell_width is legacy computational spacing, NOT physical dr.
		"""
		if mode not in ("uniform", "wall", "axis", "both"):
			raise ValueError("radial_grid_mode must be uniform, wall, axis or both")
		if isinstance(power, bool) or not np.isfinite(power) or not 1 <= power <= 4:
			raise ValueError("Need finite stretch power in [1,4]")
		# Reuse validation and preserve the historical uniform/wall grids exactly.
		base = cls.wall_stretched(cells, radius_m, power)
		if mode == "uniform" or power == 1:
			return cls.unit_interval(cells, radius_m)
		if mode == "wall":
			return base
		x = np.arange(cells + 1, dtype=float) / cells
		eta = x**power if mode == "axis" else np.where(
			x <= .5, .5*(2*x)**power, 1-.5*(2*(1-x))**power)
		edges = radius_m * eta
		if not np.all(np.diff(edges) > 0):
			raise ValueError("Radial faces must be strictly increasing")
		return cls(.5*(edges[1:]+edges[:-1]), edges, 1./cells,
		           np.diff(edges**2)/radius_m**2)


__all__ = ["RadialGrid"]
