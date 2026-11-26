"""
CINF vs normal methods comparison workflow.

Purpose
-------
For every configured solver family, this workflow runs BOTH
the normal (``code_path="normal"``) and the CINF (``code_path="cinf"``)
code paths under *identical* physics and numerics settings.  The results are
then rendered into four categories of output plots:

    data/2-d/<solver_case>/cinf/      2-D field plot for that solver case's CINF run
    data/2-d/<solver_case>/normal/    2-D field plot for that solver case's normal run
    data/1-d/                    1-D axial slice from the 1-D integrator (once)
    data/comparison/             multi-panel comparison figures

Primary comparison figures
--------------------------
cinf_vs_normal_fields_<solver_case>.png
    Side-by-side 2-D field grids (CINF row / normal row / difference row).
cinf_vs_normal_axial_<solver_case>.png
    Eight-panel axial-profile overlay (CINF solid, normal dashed).
all_cases_cinf_vs_normal_profiles.png
    Master figure: rows = profiles, columns = solver cases.
all_methods_residual_convergence.png
    Per-method fully coupled residual convergence (CINF vs normal).

Output structure
----------------
results/
  cinf_vs_normal_methods_comparison/
    <timestamp>/
      data/
        1-d/
          axial_profiles/
            full1d_axial_profiles.csv
            full1d_summary_profiles.png
            full1d_species_reaction_profiles.png
        2-d/
                    <solver_case>/
                        normal/full2d_fields.png
                        cinf/full2d_fields.png
        comparison/
                    cinf_vs_normal_fields_<solver_case>.png
                    cinf_vs_normal_axial_<solver_case>.png
                    all_cases_cinf_vs_normal_profiles.png
          all_methods_residual_convergence.png
          method_comparison_summary.csv
      metadata/
        metadata.json
      data/logs/
        run_methanation.log

Settings
--------
The workflow reads ``RUN_WORKFLOW_CONFIG_CINF_VS_NORMAL_METHODS_COMPARISON`` from
``settings/conditions/cinf_vs_normal_methods_comparison_conditions.py``.  Edit that file to
change solver families, fully coupled submethods, grid resolution, tolerances, or output flags.

Usage
-----
    python run_project.py cinf_vs_normal_methods_comparison
    python run_project.py --cinf_vs_normal_methods_comparison
"""
from __future__ import annotations

import csv
import logging
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import time

import matplotlib
import numpy as np
import matplotlib.pyplot as plt

from settings import RUN_WORKFLOW_CONFIG_CINF_VS_NORMAL_METHODS_COMPARISON
from settings.conditions.cinf_vs_normal_methods_comparison_conditions import (
    CINF_VS_NORMAL_METHODS_COMPARISON_OUTPUTS,
    CINF_VS_NORMAL_METHODS_COMPARISON_SOLVER_FAMILIES,
    CINF_VS_NORMAL_METHODS_COMPARISON_SUBMETHODS,
)
from ...logging_io import ResultPaths, configure_run_logger, write_csv, write_json
from ...models.reactor_config import MethanationReactorParams
from ...plotting import (
    save_full_2d_methanation_fields,
    save_methanation_1d_summary,
    save_steady_1d_species_profiles,
)
from ...main.run_1d_case import run_full_1d_case
from ...main.run_2d_case import run_full_2d_case
from ..workflow import _build_2d_model_config
from ..workflow_utils import full_1d_rows

LOGGER = logging.getLogger(__name__)
matplotlib.use("Agg")

_CINF_COLOR = "#1f77b4"
_NORMAL_COLOR = "#ff7f0e"
_LW_MAIN = 2.2
_LW_SECONDARY = 1.8
_DPI = 180
_FIELD_SPECS = [
    ("temperature_K", "Temperature [K]", "inferno"),
    ("mole_fraction_CO2", "CO₂ mole fraction [-]", "viridis"),
    ("mole_fraction_H2", "H₂ mole fraction [-]", "cividis"),
    ("mole_fraction_CH4", "CH₄ mole fraction [-]", "magma"),
    ("local_conversion_CO2", "Local CO₂ conversion [-]", "plasma"),
    ("reaction_rate_mol_m3_s", "Rate [mol m⁻³ s⁻¹]", "turbo"),
]
_AXIAL_PANELS = [
    ("T_centerline", "T_area_mean", "Temperature [K]", "T$_{cl}$ (centerline)", "T$_{area}$ (mean)"),
    ("X_CO2", None, "CO₂ conversion [-]", "X$_{CO2}$", None),
    ("P_bar", None, "Pressure [bar]", "P", None),
    ("x_CO2_mean", None, "CO₂ mole fraction [-]", "x$_{CO2}$", None),
    ("x_H2_mean", None, "H₂ mole fraction [-]", "x$_{H2}$", None),
    ("x_CH4_mean", None, "CH₄ mole fraction [-]", "x$_{CH4}$", None),
    ("rate_mean", None, "Rate [mol m⁻³ s⁻¹]", "r$_{rxn}$ (area mean)", None),
]


def _get_field(result, key: str) -> np.ndarray:
    if key.startswith("mole_fraction_"):
        species = key[len("mole_fraction_"):]
        return np.asarray(result.mole_fraction[species], dtype=float)
    return np.asarray(getattr(result, key), dtype=float)


def _mesh(z_m, r_m, radial_scale: float = 1.0):
    r_edges = np.asarray(r_m)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:]) * radial_scale
    return np.meshgrid(np.asarray(z_m), r_centers, indexing="ij")


def _safe_pcolor(ax, z_grid, r_grid, data, cmap):
    arr = np.asarray(data, dtype=float)
    mask = np.isfinite(arr)
    if not np.any(mask):
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return None
    vals = arr[mask]
    vmin, vmax = float(np.percentile(vals, 1.0)), float(np.percentile(vals, 99.0))
    if abs(vmax - vmin) < 1e-12:
        spread = max(abs(float(np.mean(vals))) * 1e-6, 1e-9)
        vmin -= spread
        vmax += spread
    return ax.pcolormesh(z_grid, r_grid, arr, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)


def _axial_profiles_from_result(result):
    z = np.asarray(result.z_m, dtype=float)
    temperature_field = np.asarray(result.temperature_K, dtype=float)
    rate_field = np.asarray(result.reaction_rate_mol_m3_s, dtype=float)
    return {
        "z": z,
        "T_centerline": temperature_field[:, 0],
        "T_area_mean": np.asarray(result.area_mean_temperature_K, dtype=float),
        "X_CO2": np.asarray(result.conversion_CO2, dtype=float),
        "P_bar": np.asarray(result.pressure_bar, dtype=float),
        "x_CO2_mean": np.asarray(result.area_mean_mole_fraction["CO2"], dtype=float),
        "x_H2_mean": np.asarray(result.area_mean_mole_fraction["H2"], dtype=float),
        "x_CH4_mean": np.asarray(result.area_mean_mole_fraction["CH4"], dtype=float),
        "rate_mean": rate_field.mean(axis=1),
    }


def _render_axial_panels(axes_flat, cinf_profiles, normal_profiles, title_suffix: str = ""):
    for ax, (key_a, key_b, ylabel, label_a, label_b) in zip(axes_flat, _AXIAL_PANELS):
        z_cinf = cinf_profiles["z"]
        z_normal = normal_profiles["z"]
        ax.plot(z_cinf, cinf_profiles[key_a], color=_CINF_COLOR, lw=_LW_MAIN, label=f"CINF {label_a}")
        ax.plot(z_normal, normal_profiles[key_a], color=_NORMAL_COLOR, lw=_LW_SECONDARY, ls="--", label=f"Normal {label_a}")
        if key_b:
            ax.plot(z_cinf, cinf_profiles[key_b], color=_CINF_COLOR, lw=_LW_SECONDARY, ls=":", label=f"CINF {label_b}")
            ax.plot(z_normal, normal_profiles[key_b], color=_NORMAL_COLOR, lw=1.4, ls="-.", label=f"Normal {label_b}")
        ax.set_xlabel("z [m]")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + (f" - {title_suffix}" if title_suffix else ""))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)


def save_cinf_vs_normal_2d_fields(cinf_result, normal_result, output_path: Path, *, radial_scale: float = 3.0, title: str = "CINF vs normal: 2-D field comparison") -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_fields = len(_FIELD_SPECS)
    fig, axes = plt.subplots(3, n_fields, figsize=(4.5 * n_fields, 12), constrained_layout=True)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    z_grid_cinf, r_grid_cinf = _mesh(cinf_result.z_m, cinf_result.r_m, radial_scale)
    z_grid_normal, r_grid_normal = _mesh(normal_result.z_m, normal_result.r_m, radial_scale)
    row_labels = ["CINF", "Normal", "CINF - Normal"]

    for col, (field_key, field_label, cmap) in enumerate(_FIELD_SPECS):
        cinf_data = _get_field(cinf_result, field_key)
        normal_data = _get_field(normal_result, field_key)
        cinf_plot = _safe_pcolor(axes[0, col], z_grid_cinf, r_grid_cinf, cinf_data, cmap)
        normal_plot = _safe_pcolor(axes[1, col], z_grid_normal, r_grid_normal, normal_data, cmap)
        if cinf_data.shape == normal_data.shape:
            diff = cinf_data - normal_data
        else:
            diff = np.full_like(cinf_data, np.nan)
        diff_abs = np.where(np.isfinite(diff), np.abs(diff), np.nan)
        if np.any(np.isfinite(diff_abs)):
            vmax_diff = float(np.nanpercentile(diff_abs, 99.0))
            axes[2, col].pcolormesh(z_grid_cinf, r_grid_cinf, diff, shading="auto", cmap="RdBu_r", vmin=-vmax_diff, vmax=vmax_diff)
        else:
            axes[2, col].text(0.5, 0.5, "shapes differ", ha="center", va="center", transform=axes[2, col].transAxes, fontsize=9)

        for row in range(3):
            ax = axes[row, col]
            ax.set_xlabel("z [m]")
            ax.set_ylabel(f"r × {radial_scale}" if radial_scale != 1.0 else "r [m]")
            ax.set_title(f"{row_labels[row]}  {field_label}", fontsize=9)
            ax.set_aspect("auto")

        if cinf_plot is not None:
            fig.colorbar(cinf_plot, ax=axes[0, col], label=field_label, pad=0.02)
        if normal_plot is not None:
            fig.colorbar(normal_plot, ax=axes[1, col], label=field_label, pad=0.02)

    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)


def save_cinf_vs_normal_axial_slice(cinf_result, normal_result, output_path: Path, *, title: str = "CINF vs normal: axial profiles") -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cinf_profiles = _axial_profiles_from_result(cinf_result)
    normal_profiles = _axial_profiles_from_result(normal_result)
    n_panels = len(_AXIAL_PANELS)
    ncols = 4
    nrows = (n_panels + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), constrained_layout=True)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    axes_flat = axes.reshape(-1)
    _render_axial_panels(axes_flat[:n_panels], cinf_profiles, normal_profiles)
    for ax in axes_flat[n_panels:]:
        ax.set_visible(False)
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)


def save_cinf_vs_normal_multi_case(results_by_case, output_path: Path, *, title: str = "CINF vs normal comparison - all solver cases") -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cases = list(results_by_case.keys())
    if not cases:
        return
    n_profiles = len(_AXIAL_PANELS)
    n_methods = len(cases)
    fig, axes = plt.subplots(n_profiles, n_methods, figsize=(5 * n_methods, 3.8 * n_profiles), constrained_layout=True)
    if n_methods == 1:
        axes = axes[:, None]
    if n_profiles == 1:
        axes = axes[None, :]
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for col, case_name in enumerate(cases):
        pair = results_by_case[case_name]
        cinf_result = pair.get("cinf")
        normal_result = pair.get("normal")
        cinf_profiles = _axial_profiles_from_result(cinf_result) if cinf_result is not None else None
        normal_profiles = _axial_profiles_from_result(normal_result) if normal_result is not None else None
        for row, (key_a, key_b, ylabel, _label_a, _label_b) in enumerate(_AXIAL_PANELS):
            ax = axes[row, col]
            if cinf_profiles is not None:
                ax.plot(cinf_profiles["z"], cinf_profiles[key_a], color=_CINF_COLOR, lw=_LW_MAIN, label="CINF")
                if key_b:
                    ax.plot(cinf_profiles["z"], cinf_profiles[key_b], color=_CINF_COLOR, lw=_LW_SECONDARY, ls=":")
            if normal_profiles is not None:
                ax.plot(normal_profiles["z"], normal_profiles[key_a], color=_NORMAL_COLOR, lw=_LW_SECONDARY, ls="--", label="Normal")
                if key_b:
                    ax.plot(normal_profiles["z"], normal_profiles[key_b], color=_NORMAL_COLOR, lw=1.4, ls="-.")
            if cinf_profiles is None and normal_profiles is None:
                ax.text(0.5, 0.5, "failed", ha="center", va="center", transform=ax.transAxes, fontsize=10, color="red")
            ax.set_xlabel("z [m]")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{case_name}\n{ylabel}", fontsize=9)
            ax.grid(alpha=0.3)
            if col == 0:
                ax.legend(fontsize=7)

    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)


def save_cinf_method_residual_summary(residual_by_method, output_path: Path, *, title: str = "Residual convergence - CINF vs normal") -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    methods = list(residual_by_method.keys())
    if not methods:
        return
    n_methods = len(methods)
    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 4.5), constrained_layout=True)
    if n_methods == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=12, fontweight="bold")

    for ax, method in zip(axes, methods):
        pair = residual_by_method[method]
        for code_path, color, linestyle in (("cinf", _CINF_COLOR, "-"), ("normal", _NORMAL_COLOR, "--")):
            history = pair.get(code_path) or []
            if history:
                evaluations = np.asarray([row.get("residual_evaluation", np.nan) for row in history])
                residual_inf = np.asarray([row.get("residual_norm_inf", np.nan) for row in history])
                ax.plot(evaluations, residual_inf, color=color, ls=linestyle, lw=2.0, label=code_path.upper())
        ax.set_yscale("log")
        ax.set_xlabel("Residual evaluations")
        ax.set_ylabel("||r||∞")
        ax.set_title(f"Residual: {method}")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Internal: comparison cases and one run
# ---------------------------------------------------------------------------

def _comparison_cases() -> list[dict[str, str | None]]:
    cases: list[dict[str, str | None]] = []
    for solver_family in CINF_VS_NORMAL_METHODS_COMPARISON_SOLVER_FAMILIES:
        if solver_family in {"fully_coupled", "fully_coupled"}:
            for submethod in CINF_VS_NORMAL_METHODS_COMPARISON_SUBMETHODS:
                cases.append(
                    {
                        "case_name": f"fully_coupled_{submethod}",
                        "solver_family": "fully_coupled",
                        "fully_coupled_submethod": submethod,
                    }
                )
        else:
            cases.append(
                {
                    "case_name": solver_family,
                    "solver_family": solver_family,
                    "fully_coupled_submethod": None,
                }
            )
    return cases


def _internal_solver_type(solver_family: str, code_path: str) -> str:
    return f"cinf_{solver_family}" if code_path == "cinf" else solver_family


def _residual_history(result) -> list:
    if result is None:
        return []
    return list(
        getattr(result, "fully_coupled_residual_history", None)
        or getattr(result, "fully_coupled_residual_history", None)
        or getattr(result, "cinf_global_residual_history", None)
        or []
    )


def _run_single(config, params, solver_family: str, code_path: str, fully_coupled_submethod: str | None):
    """Run one 2-D case; return (result | None, error_str | None)."""
    numerics = config.numerics
    two_d = numerics.two_d
    transport = config.transport
    solver_type = _internal_solver_type(solver_family, code_path)
    algorithm_mode = code_path
    resolved_submethod = fully_coupled_submethod or two_d.solver.fully_coupled.method
    LOGGER.info(
        "  solver_family=%s  code_path=%s  fully_coupled_submethod=%s",
        solver_family,
        code_path,
        resolved_submethod if solver_family == "fully_coupled" else "n/a",
    )
    try:
        config_2d = _build_2d_model_config(numerics, transport, solver_type=solver_type, algorithm_mode=algorithm_mode)
        config_2d = replace(
            config_2d,
            solver=replace(
                config_2d.solver,
                fully_coupled=replace(
                    config_2d.solver.fully_coupled,
                    method=resolved_submethod,
                    logging=replace(config_2d.solver.fully_coupled.logging, fully_coupled_write_residual_plot=False),
                ),
            ),
        )
        result = run_full_2d_case(
            params,
            config.geometry.length_m,
            config.geometry.diameter_m,
            config_2d=config_2d,
        )
        T_out = float(np.asarray(result.area_mean_temperature_K, dtype=float)[-1])
        X_out = float(np.asarray(result.conversion_CO2, dtype=float)[-1])
        LOGGER.info(
            "  solver_family=%s  code_path=%s  completed  T_out=%.2f K  X_CO2=%.4f",
            solver_family, code_path, T_out, X_out,
        )
        return result, None
    except Exception as exc:
        LOGGER.warning("  solver_family=%s  code_path=%s  FAILED: %s", solver_family, code_path, exc)
        return None, str(exc)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_cinf_vs_normal_methods_comparison_workflow() -> dict:
    """Run the CINF vs normal methods comparison workflow and return a metadata dict."""
    config = RUN_WORKFLOW_CONFIG_CINF_VS_NORMAL_METHODS_COMPARISON
    numerics = config.numerics
    two_d = numerics.two_d
    steady_1d_numerics = numerics.steady_1d
    output_cfg = config.output
    requested_outputs = {s.lower() for s in CINF_VS_NORMAL_METHODS_COMPARISON_OUTPUTS}

    def wants(name: str) -> bool:
        return "all" in requested_outputs or name.lower() in requested_outputs

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_root = Path(output_cfg.results_root) / "cinf_vs_normal_methods_comparison" / timestamp
    paths = ResultPaths(run_root)
    paths.ensure_directories()
    log = configure_run_logger(paths.run_log)
    log.info("Run folder: %s", run_root.resolve())
    log.info("=== CINF method-comparison workflow ===")
    cases = _comparison_cases()
    log.info(
        "Solver cases: %s  |  Nz=%d  Nr=%d",
        ", ".join(str(case["case_name"]) for case in cases), two_d.basic.Nz, two_d.basic.Nr,
    )

    params = MethanationReactorParams.from_workflow_blocks(
        config.inlet, config.geometry, config.cooling, config.kinetics
    )

    # -----------------------------------------------------------------------
    # 1. Optional 1-D reference run
    # -----------------------------------------------------------------------
    steady_1d = None
    if output_cfg.run_1d:
        log.info("Running 1-D reference integrator...")
        steady_1d = run_full_1d_case(
            params, config.geometry.length_m, config.geometry.diameter_m,
            steady_1d_numerics.method,
            print_progress=steady_1d_numerics.print_progress,
            log_every_n_eval_points=steady_1d_numerics.log_every_n_eval_points,
        )
        log.info(
            "1-D done: T_out=%.2f K  X_CO2=%.4f  success=%s",
            float(np.asarray(steady_1d.temperature_K)[-1]),
            float(np.asarray(steady_1d.conversion_CO2)[-1]),
            steady_1d.solver_success,
        )
        if wants("one_d_axial_csv"):
            write_csv(paths.one_d_axial_csv, full_1d_rows(steady_1d))
        if wants("one_d_summary_plot"):
            save_methanation_1d_summary(steady_1d, paths.one_d_summary_png)
        if wants("one_d_species_plot"):
            save_steady_1d_species_profiles(steady_1d, paths.one_d_species_png)

    # -----------------------------------------------------------------------
    # 2. 2-D runs: all normal cases first, then all CINF cases.
    # -----------------------------------------------------------------------
    results_by_case: dict[str, dict[str, object]] = {
        str(case["case_name"]): {} for case in cases
    }
    residuals_by_case: dict[str, dict[str, list]] = {
        str(case["case_name"]): {} for case in cases
    }
    summary_by_case: dict[str, dict[str, object]] = {
        str(case["case_name"]): {
            "solver_case": str(case["case_name"]),
            "solver_family": str(case["solver_family"]),
            "submethod": case["fully_coupled_submethod"] or "",
        }
        for case in cases
    }

    for code_path in ("normal", "cinf"):
        log.info("\n=== Running all %s code-path cases ===", code_path.upper())
        for case in cases:
            case_name = str(case["case_name"])
            solver_family = str(case["solver_family"])
            fully_coupled_submethod = case["fully_coupled_submethod"]
            started = time.perf_counter()
            log.info("\n--- Solver case: %s | code_path=%s ---", case_name, code_path)
            result, error = _run_single(config, params, solver_family, code_path, fully_coupled_submethod)
            elapsed_s = time.perf_counter() - started
            results_by_case[case_name][code_path] = result
            residuals_by_case[case_name][code_path] = _residual_history(result)

            if result is not None:
                log.info("  [%s/%s] completed in %.1f s", case_name, code_path, elapsed_s)
            else:
                log.warning("  [%s/%s] failed after %.1f s", case_name, code_path, elapsed_s)

            if result is not None and wants("two_d_fields_plot"):
                field_out = run_root / "data" / "2-d" / case_name / code_path / "full2d_fields.png"
                field_out.parent.mkdir(parents=True, exist_ok=True)
                save_full_2d_methanation_fields(result, field_out)
                log.info("  [%s/%s] fields plot -> %s", case_name, code_path, field_out)

            row = summary_by_case[case_name]
            row[f"{code_path}_completed"] = result is not None
            row[f"{code_path}_error"] = error or ""
            if result is not None:
                T_arr = np.asarray(result.area_mean_temperature_K, dtype=float)
                X_arr = np.asarray(result.conversion_CO2, dtype=float)
                history = _residual_history(result)
                row[f"{code_path}_T_out_K"] = float(T_arr[-1])
                row[f"{code_path}_X_CO2_out"] = float(X_arr[-1])
                row[f"{code_path}_final_residual_inf"] = float(history[-1].get("residual_norm_inf", np.nan)) if history else float("nan")
            else:
                row[f"{code_path}_T_out_K"] = float("nan")
                row[f"{code_path}_X_CO2_out"] = float("nan")
                row[f"{code_path}_final_residual_inf"] = float("nan")

    summary_rows = list(summary_by_case.values())

    for case in cases:
        case_name = str(case["case_name"])
        pair = results_by_case[case_name]
        cinf_r = pair.get("cinf")
        normal_r = pair.get("normal")
        if cinf_r is not None and normal_r is not None:
            if wants("cinf_vs_normal_fields_plot"):
                fp = run_root / "data" / "comparison" / f"cinf_vs_normal_fields_{case_name}.png"
                save_cinf_vs_normal_2d_fields(
                    cinf_r, normal_r, fp,
                    title=f"CINF vs normal: 2-D fields - {case_name}",
                )
                log.info("  [%s] 2-D comparison fields -> %s", case_name, fp.name)
            if wants("cinf_vs_normal_axial_plot"):
                ap = run_root / "data" / "comparison" / f"cinf_vs_normal_axial_{case_name}.png"
                save_cinf_vs_normal_axial_slice(
                    cinf_r, normal_r, ap,
                    title=f"CINF vs normal: axial profiles - {case_name}",
                )
                log.info("  [%s] axial comparison -> %s", case_name, ap.name)

    # -----------------------------------------------------------------------
    # 3. Aggregated / master comparison plots
    # -----------------------------------------------------------------------
    if wants("all_cases_multi_profile_plot"):
        master_plot = run_root / "data" / "comparison" / "all_cases_cinf_vs_normal_profiles.png"
        save_cinf_vs_normal_multi_case(
            results_by_case, master_plot,
            title="All solver cases - CINF vs normal axial profiles",
        )
        log.info("Master multi-method plot -> %s", master_plot.name)

    if wants("all_methods_residual_plot"):
        res_plot = run_root / "data" / "comparison" / "all_methods_residual_convergence.png"
        save_cinf_method_residual_summary(
            residuals_by_case, res_plot,
            title="Residual convergence - CINF vs normal",
        )
        log.info("Residual convergence plot -> %s", res_plot.name)

    if wants("comparison_summary_csv") and summary_rows:
        summ_csv = run_root / "data" / "comparison" / "method_comparison_summary.csv"
        summ_csv.parent.mkdir(parents=True, exist_ok=True)
        with summ_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        log.info("Summary CSV -> %s", summ_csv.name)

    # -----------------------------------------------------------------------
    # 4. Metadata
    # -----------------------------------------------------------------------
    meta_successful = {
        m: {cp: r is not None for cp, r in pair.items()}
        for m, pair in results_by_case.items()
    }
    metadata = {
        "workflow": "cinf_vs_normal_methods_comparison",
        "run_root": str(run_root),
        "solver_families": list(CINF_VS_NORMAL_METHODS_COMPARISON_SOLVER_FAMILIES),
        "submethods": list(CINF_VS_NORMAL_METHODS_COMPARISON_SUBMETHODS),
        "solver_cases": [str(case["case_name"]) for case in cases],
        "numerics": {
            "two_d": {
                "basic": {
                    "Nz": two_d.basic.Nz,
                    "Nr": two_d.basic.Nr,
                    "radial_discretization": two_d.basic.radial_discretization,
                },
                "solver": {
                    "solver_type": two_d.solver.solver_type,
                    "algorithm_mode": two_d.solver.algorithm_mode,
                },
                "fully_coupled": {
                    "method": two_d.solver.fully_coupled.method,
                },
            },
            "code_paths": ["normal", "cinf"],
        },
        "runs": meta_successful,
        "summary": summary_rows,
    }
    write_json(paths.metadata_json, metadata)
    log.info("Saved metadata: %s", paths.metadata_json)
    log.info("Saved log: %s", paths.run_log)
    return metadata


__all__ = ["run_cinf_vs_normal_methods_comparison_workflow"]
