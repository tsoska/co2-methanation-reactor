"""Stage 10K: independently benchmark reactor radial conduction + Robin cooling.

The SAME production finite-volume cylindrical divergence and wall resistance
are used, but the gas, chemistry, pellets and axial heat transport are off.
The comparator is the analytical Bessel-series transient cylinder solution,
cell-AVERAGED over each annulus (not simply sampled at its centre).

PowerShell, inside methanation_reactor:
  uv run python run_transient_stage10k.py --t-end 0.1
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.special import j0, j1

from archive.legacy_scripts.run_transient_stage10b import build
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import (
    TwoTemperatureErgunEOSSpatialRHS,
)


def parse_grids(value: str) -> tuple[int, ...]:
    try:
        grids = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise ValueError("Use comma-separated radial cell counts, e.g. 4,6,8,10,16") from exc
    if (len(grids) < 3 or any(n < 2 or n > 256 for n in grids)
            or any(b <= a for a, b in zip(grids, grids[1:]))):
        raise ValueError("Need at least 3 strictly increasing radial grids, 2..256")
    return grids


def eigenvalues_robin(biot: float, modes: int) -> np.ndarray:
    """Positive eigenvalues satisfying mu*J1(mu) = Bi*J0(mu)."""
    if not np.isfinite(biot) or biot <= 0 or not 10 <= modes <= 400:
        raise ValueError("Require Bi > 0 and 10..400 Bessel modes")
    roots = np.empty(modes)
    for index in range(modes):
        a = index * np.pi
        b = (index + 1) * np.pi
        roots[index] = brentq(lambda mu: mu*j1(mu) - biot*j0(mu),
                              a if index else 1e-12, b,
                              xtol=1e-12, rtol=1e-14)
    return roots


class AnalyticalCylinder:
    """Cylindrical Robin cooling from initially uniform T0 to ambient Tw."""

    def __init__(self, *, radius: float, k: float, rho_cp: float, h: float,
                 initial_temperature: float, coolant_temperature: float,
                 time_s: float, modes: int = 180):
        if not all(np.isfinite(x) and x > 0 for x in
                   (radius, k, rho_cp, h, time_s)):
            raise ValueError("Radius, k, rhoCp, h and physical time must be positive")
        self.radius = float(radius)
        self.k = float(k)
        self.rho_cp = float(rho_cp)
        self.h = float(h)
        self.initial_temperature = float(initial_temperature)
        self.coolant_temperature = float(coolant_temperature)
        self.time_s = float(time_s)
        self.alpha = k / rho_cp
        self.biot = h * radius / k
        self.fourier = self.alpha * time_s / radius**2
        self.mu = eigenvalues_robin(self.biot, modes)
        # Fourier-Bessel coefficient for initial uniform excess temperature.
        self.coeff = (2 * j1(self.mu) /
                      (self.mu * (j0(self.mu)**2 + j1(self.mu)**2)))
        self.amplitudes = self.coeff * np.exp(-self.fourier * self.mu**2)
        # A large final exponential factor means the series may be truncated.
        self.tail_indicator = float(np.exp(-self.fourier * self.mu[-1]**2))
        if self.tail_indicator > 1e-10:
            raise ValueError("Analytical series not converged at this short time; increase --modes")

    def temperature(self, radius_points: np.ndarray) -> np.ndarray:
        points = np.atleast_1d(np.asarray(radius_points, dtype=float))
        if np.any(points < 0) or np.any(points > self.radius * (1 + 1e-12)):
            raise ValueError("Requested positions must lie inside the cylinder")
        shape = j0(np.outer(self.mu, points / self.radius))
        return (self.coolant_temperature
                + (self.initial_temperature - self.coolant_temperature)
                * (self.amplitudes @ shape))

    def annular_means(self, radial_edges: np.ndarray) -> np.ndarray:
        """Exact annular averages of the Bessel solution: volume-consistent FV test."""
        edges = np.asarray(radial_edges, dtype=float)
        if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
            raise ValueError("Expected strictly increasing radial face positions")
        if edges[0] < 0 or edges[-1] > self.radius * (1 + 1e-12):
            raise ValueError("Radial faces outside cylinder")
        outer, inner = edges[1:], edges[:-1]
        uo = self.mu[:, None] * outer[None, :] / self.radius
        ui = self.mu[:, None] * inner[None, :] / self.radius
        mean_basis = ((2 * self.radius / self.mu[:, None]) *
                      (outer[None, :] * j1(uo) - inner[None, :] * j1(ui)) /
                      (outer**2 - inner**2)[None, :])
        return (self.coolant_temperature
                + (self.initial_temperature - self.coolant_temperature)
                * (self.amplitudes @ mean_basis))

    @property
    def wall_temperature(self) -> float:
        return float(self.temperature(np.array([self.radius]))[0])

    @property
    def outward_wall_flux(self) -> float:
        return self.h * (self.wall_temperature - self.coolant_temperature)


def make_production_operator(radial_cells: int, stretch_power: float = 1.0):
    """Instantiate the ACTUAL production heat-transfer coefficients and FVM geometry.

    Pellet disabled; the full reactor model is constructed but never solved.
    """
    model = build(pellet="none", film=False, nz=2, nr=radial_cells,
                  radial_stretch_power=stretch_power)
    return TwoTemperatureErgunEOSSpatialRHS(model, reaction_enabled=False)


def isolated_production_radial_rhs(op, theta: np.ndarray) -> np.ndarray:
    """Linear radial+Robin term lifted verbatim from Stage 10I solid RHS.

    theta = T_s - Tw; no axial flux, no gas coupling, no reaction source.
    Reuses op._divergence, op.wall_h_eff and op.wall_av from production.
    """
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (op.nr,):
        raise ValueError("Theta must have one scalar per radial FV annulus")
    solid = np.broadcast_to(theta, (op.nz, op.nr))
    qz = np.zeros((op.nz + 1, op.nr))
    qr = np.zeros((op.nz, op.nr + 1))
    qr[:, 1:-1] = op.lr * (solid[:, :-1] - solid[:, 1:]) / op.radial_center_distances
    radial_conduction = op._divergence(qz, qr)
    wall = np.zeros_like(radial_conduction)
    wall[:, -1] = -op.wall_h_eff * op.wall_av * solid[:, -1]
    result = (radial_conduction + wall) / op.solid_rho_cp
    np.testing.assert_allclose(result[0], result[-1], atol=1e-12)
    return result[0]


def production_matrix(op) -> csr_matrix:
    """Matrix-free-to-matrix extraction of the existing linear spatial operator."""
    eye = np.eye(op.nr)
    generator = np.column_stack(
        [isolated_production_radial_rhs(op, eye[:, j]) for j in range(op.nr)])
    if not np.all(np.isfinite(generator)):
        raise ValueError("Production operator produced a nonfinite generator")
    if np.any(np.diag(generator) >= 0):
        raise ValueError("Positive diagonal in diffusion generator")
    return csr_matrix(generator)


def solve_radial_only(op, *, initial_temperature: float, time_s: float):
    """Spatial FVM solution with essentially exact time integration via matrix exponential."""
    generator = production_matrix(op)
    theta0 = np.full(op.nr, initial_temperature - op.twall)
    theta = expm_multiply(generator * time_s, theta0)
    return np.asarray(theta + op.twall, dtype=float), generator


def weighted_errors(fv_values: np.ndarray, exact_means: np.ndarray,
                    radial_edges: np.ndarray) -> dict[str, float]:
    weights = np.diff(np.asarray(radial_edges, dtype=float)**2)
    delta = np.asarray(fv_values) - np.asarray(exact_means)
    if delta.shape != weights.shape:
        raise ValueError("Field and radial weights mismatch")
    return {
        "L1_K": float(np.sum(np.abs(delta) * weights) / np.sum(weights)),
        "L2_K": float(np.sqrt(np.sum(delta**2 * weights) / np.sum(weights))),
        "Linf_K": float(np.max(np.abs(delta))),
    }


def run_stage10k(*, grids: str = "4,6,8,10,16,24,32,48,64,96,128",
                 time_s: float = 0.1, initial_temperature: float = 550.0,
                 modes: int = 180, output_dir: str = "results/stage10k",
                 plots: bool = True) -> dict:
    numbers = parse_grids(grids)
    first = make_production_operator(numbers[0])
    physical = dict(radius=float(first.r_edges[-1]), k=float(first.lr),
                    rho_cp=float(first.solid_rho_cp), h=float(first.hwall),
                    initial_temperature=float(initial_temperature),
                    coolant_temperature=float(first.twall), time_s=float(time_s),
                    modes=int(modes))
    exact = AnalyticalCylinder(**physical)
    # An additional independent series truncation check, at wall and in volume.
    longer = AnalyticalCylinder(**{**physical, "modes": min(400, modes + 30)})
    series_error = float(np.max(np.abs(
        longer.temperature(np.linspace(0, physical["radius"], 33)) -
        exact.temperature(np.linspace(0, physical["radius"], 33)))))
    if series_error > 1e-7:
        raise ValueError("Bessel-series truncation error exceeds 1e-7 K")

    rows = []
    snapshots = {}
    for nr in numbers:
        op = first if nr == numbers[0] else make_production_operator(nr)
        if not np.allclose(
                [op.r_edges[-1], op.lr, op.solid_rho_cp, op.hwall, op.twall],
                [physical["radius"], physical["k"], physical["rho_cp"],
                 physical["h"], physical["coolant_temperature"]],
                rtol=1e-12, atol=1e-12):
            raise ValueError("Physical coefficients changed when refining mesh")
        ts, generator = solve_radial_only(
            op, initial_temperature=initial_temperature, time_s=time_s)
        exact_means = exact.annular_means(op.r_edges)
        errors = weighted_errors(ts, exact_means, op.r_edges)
        # The model's physically consistent wall flux is evaluated with h_eff,
        # NOT by extrapolating the cell-centre curve to r/R=1.
        outward_flux = float(op.wall_h_eff * (ts[-1] - op.twall))
        surface_t = float(op.twall + outward_flux / op.hwall)
        dt = generator @ (ts - op.twall)
        annulus_areas = np.pi * np.diff(op.r_edges**2)
        energy_rate_per_length = float(op.solid_rho_cp * np.dot(annulus_areas, dt))
        cooling_per_length = float(2 * np.pi * op.r_edges[-1] * outward_flux)
        energy_defect = abs(energy_rate_per_length + cooling_per_length)
        row = {
            "Nr": nr, "dr_m": float(op.dr), "wall_h_eff_W_m2_K": float(op.wall_h_eff),
            **errors, "last_cell_temperature_K": float(ts[-1]),
            "wall_surface_temperature_FVM_K": surface_t,
            "wall_flux_FVM_W_m2": outward_flux,
            "wall_flux_exact_W_m2": float(exact.outward_wall_flux),
            "wall_flux_absolute_error_W_m2": abs(outward_flux - exact.outward_wall_flux),
            "wall_flux_relative_error": abs(outward_flux - exact.outward_wall_flux)
                                        / abs(exact.outward_wall_flux),
            "energy_balance_defect_W_per_m": energy_defect,
            "energy_balance_relative_defect": energy_defect / max(1., abs(cooling_per_length)),
        }
        rows.append(row)
        snapshots[nr] = {"r_m": op.r.copy(), "temperature_K": ts.copy()}
        print(f"Nr={nr:3d} | L2={errors['L2_K']:.6g} K | "
              f"wall flux relative error={100*row['wall_flux_relative_error']:.4g}% | "
              f"energy defect={row['energy_balance_relative_defect']:.2e}", flush=True)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / "stage10k_cylinder_robin"
    csv_path = stem.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure_paths = []
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.linspace(0., exact.radius, 501)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
        axes[0].plot(x / exact.radius, exact.temperature(x), "k-", lw=2,
                     label="Analytical Bessel series")
        selected = sorted({numbers[0], numbers[min(1, len(numbers)-1)],
                           numbers[len(numbers)//2], numbers[-1]})
        for nr in selected:
            snap = snapshots[nr]
            axes[0].plot(snap["r_m"] / exact.radius, snap["temperature_K"],
                         "o--", ms=3, label=f"FV Nr={nr} (annular means)")
        axes[0].set(xlabel="r/R", ylabel="Solid temperature (K)",
                    title=f"Radial cooling at t={time_s:g} s")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=.25)
        axes[1].loglog([x["Nr"] for x in rows], [x["L2_K"] for x in rows], "o-",
                       label="FV vs exact annular means: volume L2")
        axes[1].set(xlabel="Radial FVM cells Nr", ylabel="L2 temperature difference (K)",
                    title="Spatial convergence vs analytical solution")
        axes[1].grid(True, which="both", alpha=.25)
        axes[1].legend(fontsize=8)
        fig_path = str(stem) + "_profiles_and_convergence.png"
        fig.savefig(fig_path, dpi=170)
        plt.close(fig)
        figure_paths.append(fig_path)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        axes[0].plot([x["Nr"] for x in rows], [x["wall_flux_FVM_W_m2"] for x in rows],
                     "o-", label="FVM Robin wall flux")
        axes[0].axhline(exact.outward_wall_flux, color="k", ls="--",
                        label="Exact Robin wall flux")
        axes[0].set(xlabel="Nr", ylabel="Outward wall flux (W/m²)",
                    title="Physically consistent wall heat flux")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=.25)
        axes[1].loglog([x["Nr"] for x in rows],
                       [max(x["wall_flux_relative_error"], 1e-15) for x in rows],
                       "o-", label="Relative wall flux error")
        axes[1].set(xlabel="Nr", ylabel="Relative wall flux error",
                    title="Robin boundary convergence")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, which="both", alpha=.25)
        fig_path = str(stem) + "_wall_flux.png"
        fig.savefig(fig_path, dpi=170)
        plt.close(fig)
        figure_paths.append(fig_path)

    report = {
        "benchmark": "Stage 10K: isolated cylindrical radial conduction and Robin cooling",
        "production_operator": (
            "Production TwoTemperatureErgunEOSSpatialRHS._divergence, lr, dr, "
            "wall_h_eff, wall_av and solid_rho_cp; axial/gas/reaction sources zero"
        ),
        "time_integration": "Matrix exponential of production FVM linear operator (no BDF error)",
        "analytical_reference": "Cylinder Fourier-Bessel series with convective Robin wall",
        "comparison": "Exact annular volume averages (not pointwise cell-centre temperatures)",
        "physical_parameters": physical,
        "Bi": exact.biot, "Fo": exact.fourier,
        "alpha_m2_s": exact.alpha,
        "diffusion_length_sqrt_alpha_t_m": float(np.sqrt(exact.alpha * time_s)),
        "analytical_wall_temperature_K": exact.wall_temperature,
        "analytical_outward_wall_flux_W_m2": exact.outward_wall_flux,
        "series_truncation_error_check_K": series_error,
        "series_tail_indicator": exact.tail_indicator,
        "results": rows,
        "figures": figure_paths,
        "limitations": (
            "This verifies ONLY the isolated radial solid diffusion and Robin "
            "boundary subsystem at the model's configured geometry/parameters. "
            "It does not validate the coupled gas/solid energy, kinetics, "
            "pellet transport, axial transport, or the full transient reactor. "
            "Analytical wall T is a true boundary value, whereas Stage 10J "
            "endpoints are unphysical linear extrapolations of cell-centred data."
        ),
    }
    json_path = stem.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved: {csv_path}, {json_path}")
    print(f"Bi={exact.biot:.5g}, Fo={exact.fourier:.5g}, "
          f"sqrt(alpha*t)={np.sqrt(exact.alpha*time_s)*1e3:.4g} mm")
    if plots:
        print("Plots:", *figure_paths, sep="\n  ")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t-end", type=float, default=.1)
    parser.add_argument("--grids", default="4,6,8,10,16,24,32,48,64,96,128")
    parser.add_argument("--modes", type=int, default=180)
    parser.add_argument("--output-dir", default="results/stage10k")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    run_stage10k(grids=args.grids, time_s=args.t_end, modes=args.modes,
                 output_dir=args.output_dir, plots=not args.no_plots)


if __name__ == "__main__":
    main()
