from __future__ import annotations

import csv
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from settings import (
    CASE_DESCRIPTIONS,
    FULLY_COUPLED_METHODS_TO_COMPARE,
    METHODS_COMPARISON_OUTPUTS,
    RUN_WORKFLOW_CONFIG_METHODS_COMPARISON,
    SOLVER_FAMILIES_TO_COMPARE,
)
from ..workflow import run_reactor_workflow


def _comparison_cases() -> list[dict[str, str | None]]:
    cases: list[dict[str, str | None]] = []
    for solver_family in SOLVER_FAMILIES_TO_COMPARE:
        if solver_family == "fully_coupled":
            for method in FULLY_COUPLED_METHODS_TO_COMPARE:
                cases.append(
                    {
                        "case_name": f"fully_coupled_{method}",
                        "solver_family": "fully_coupled",
                        "submethod": method,
                    }
                )
        else:
            cases.append(
                {
                    "case_name": solver_family,
                    "solver_family": solver_family,
                    "submethod": None,
                }
            )
    return cases


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _resolve_output_path(run_root: Path, metadata: dict[str, object], output_key: str, fallback_glob: str) -> Path:
    outputs = metadata.get("outputs", {}) if isinstance(metadata, dict) else {}
    if isinstance(outputs, dict):
        configured_path = outputs.get(output_key)
        if isinstance(configured_path, str) and configured_path.strip():
            candidate = Path(configured_path)
            if not candidate.is_absolute():
                candidate = Path.cwd() / candidate
            if candidate.exists():
                return candidate
    matches = sorted(run_root.glob(fallback_glob))
    if matches:
        return matches[0]
    return run_root / fallback_glob


def _load_xy(rows: list[dict[str, str]], x_key: str, y_key: str) -> tuple[np.ndarray, np.ndarray]:
    x_vals: list[float] = []
    y_vals: list[float] = []
    for row in rows:
        try:
            x_vals.append(float(row[x_key]))
            y_vals.append(float(row[y_key]))
        except (KeyError, ValueError, TypeError):
            continue
    if not x_vals:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    x = np.asarray(x_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    order = np.argsort(x)
    return x[order], y[order]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_method_comparisons(
    method_series: dict[str, dict[str, np.ndarray]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    for case_name, series in method_series.items():
        z = series.get("z", np.asarray([], dtype=float))
        t_center = series.get("temperature_centerline", np.asarray([], dtype=float))
        conversion = series.get("conversion_area", np.asarray([], dtype=float))
        residual_eval = series.get("residual_eval", np.asarray([], dtype=float))
        residual_inf = series.get("residual_inf", np.asarray([], dtype=float))

        if z.size > 0 and t_center.size == z.size:
            axes[0].plot(z, t_center, linewidth=2.0, label=case_name)
        if z.size > 0 and conversion.size == z.size:
            axes[1].plot(z, 100.0 * conversion, linewidth=2.0, label=case_name)
        if residual_eval.size > 0 and residual_inf.size == residual_eval.size:
            valid_mask = np.isfinite(residual_eval) & np.isfinite(residual_inf) & (residual_inf > 0.0)
            if np.any(valid_mask):
                axes[2].plot(residual_eval[valid_mask], residual_inf[valid_mask], linewidth=2.0, label=case_name)

    axes[0].set_xlabel("Axial position z [m]")
    axes[0].set_ylabel("Centerline temperature [K]")
    axes[0].set_title("2-D solver comparison: centerline temperature")
    axes[0].grid(alpha=0.3)
    if axes[0].lines:
        axes[0].legend()

    axes[1].set_xlabel("Axial position z [m]")
    axes[1].set_ylabel("CO2 conversion [%]")
    axes[1].set_title("2-D solver comparison: area-mean conversion")
    axes[1].grid(alpha=0.3)
    if axes[1].lines:
        axes[1].legend()

    axes[2].set_xlabel("Residual evaluations (nfev samples)")
    axes[2].set_ylabel("Residual $||r||_\\infty$")
    axes[2].set_title("2-D solver comparison: convergence")
    axes[2].set_yscale("log")
    axes[2].grid(alpha=0.3)
    if axes[2].lines:
        axes[2].legend()

    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run_normal_methods_comparison_workflow() -> dict[str, str]:
    base_config = RUN_WORKFLOW_CONFIG_METHODS_COMPARISON
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    workflow_root = Path(base_config.output.results_root) / timestamp
    methods_root = workflow_root / "methods"
    comparison_root = workflow_root / "comparison"
    methods_root.mkdir(parents=True, exist_ok=True)
    comparison_root.mkdir(parents=True, exist_ok=True)
    requested_comparison_outputs = {name.lower() for name in METHODS_COMPARISON_OUTPUTS}
    cases = _comparison_cases()

    summary_rows: list[dict[str, object]] = []
    method_series: dict[str, dict[str, np.ndarray]] = {}
    interrupted = False

    for case in cases:
        case_name = str(case["case_name"])
        solver_family = str(case["solver_family"])
        submethod = case["submethod"]
        description = CASE_DESCRIPTIONS.get(str(submethod or solver_family), "unknown")
        print(f"\n--- Running case: {case_name} [{description}] ---")

        two_d = replace(base_config.numerics.two_d, solver=replace(base_config.numerics.two_d.solver, solver_type=solver_family, algorithm_mode="normal"))
        if solver_family == "fully_coupled" and submethod is not None:
            two_d = replace(two_d, solver=replace(two_d.solver, fully_coupled=replace(two_d.solver.fully_coupled, method=str(submethod))))

        numerics = replace(base_config.numerics, two_d=two_d)
        output = replace(
            base_config.output,
            results_root=methods_root,
            run_folder_name=case_name,
        )
        cfg = replace(base_config, numerics=numerics, output=output)

        metadata: dict[str, object] = {}
        try:
            metadata = run_reactor_workflow(cfg)
            run_root = Path(str(metadata["run_root"]))
            success = True
            error_message = ""
        except BaseException as exc:
            run_root = Path("")
            success = False
            error_message = str(exc)
            print(f"Case failed: {case_name} -> {error_message}")
            if isinstance(exc, KeyboardInterrupt):
                interrupted = True

        row: dict[str, object] = {
            "case_name": case_name,
            "solver_family": solver_family,
            "submethod": str(submethod or ""),
            "description": description,
            "success": success,
            "run_root": str(run_root) if success else "",
            "error": error_message,
            "outlet_temperature_area_mean_K": np.nan,
            "outlet_temperature_centerline_K": np.nan,
            "outlet_pressure_bar": np.nan,
            "outlet_CO2_conversion": np.nan,
            "axial_mean_temperature_area_mean_K": np.nan,
            "axial_mean_temperature_centerline_K": np.nan,
            "axial_max_temperature_area_mean_K": np.nan,
            "axial_max_temperature_centerline_K": np.nan,
            "axial_mean_CO2_conversion": np.nan,
            "axial_max_CO2_conversion": np.nan,
            "exit_section_area_mean_conversion_CO2": np.nan,
            "one_d_outlet_temperature_K": np.nan,
            "one_d_outlet_CO2_conversion": np.nan,
            "delta_outlet_temperature_vs_1d_K": np.nan,
            "delta_outlet_CO2_conversion_vs_1d": np.nan,
            "final_residual_norm_inf": np.nan,
            "residual_evaluations_logged": 0,
        }

        if success:
            axial_csv = _resolve_output_path(
                run_root,
                metadata,
                "two_d_validation_axial_centerline_csv",
                "data/2-d/validation/*axial_centerline_profiles.csv",
            )
            residual_csv = _resolve_output_path(
                run_root,
                metadata,
                "two_d_fully_coupled_residual_csv",
                "data/2-d/diagnostics/*fully_coupled_residual_history.csv",
            )
            axial_rows = _read_csv_rows(axial_csv)
            residual_rows = _read_csv_rows(residual_csv) if solver_family == "fully_coupled" else []

            z, t_centerline = _load_xy(axial_rows, "z_m", "temperature_centerline_K")
            _, t_area_mean = _load_xy(axial_rows, "z_m", "temperature_area_mean_K")
            _, conversion_area = _load_xy(axial_rows, "z_m", "area_mean_conversion_CO2")
            _, pressure_bar = _load_xy(axial_rows, "z_m", "pressure_bar")
            evals, residual_inf = _load_xy(residual_rows, "residual_evaluation", "residual_norm_inf")

            method_series[case_name] = {
                "z": z,
                "temperature_centerline": t_centerline,
                "conversion_area": conversion_area,
                "residual_eval": evals,
                "residual_inf": residual_inf,
            }

            if axial_rows:
                row["outlet_temperature_area_mean_K"] = float(axial_rows[-1]["temperature_area_mean_K"])
                row["outlet_temperature_centerline_K"] = float(axial_rows[-1]["temperature_centerline_K"])
                row["outlet_pressure_bar"] = float(axial_rows[-1]["pressure_bar"])
                row["outlet_CO2_conversion"] = float(axial_rows[-1]["area_mean_conversion_CO2"])
                row["exit_section_area_mean_conversion_CO2"] = float(axial_rows[-1]["area_mean_conversion_CO2"])

            if t_area_mean.size > 0:
                row["axial_mean_temperature_area_mean_K"] = float(np.mean(t_area_mean))
                row["axial_max_temperature_area_mean_K"] = float(np.max(t_area_mean))
            if t_centerline.size > 0:
                row["axial_mean_temperature_centerline_K"] = float(np.mean(t_centerline))
                row["axial_max_temperature_centerline_K"] = float(np.max(t_centerline))
            if conversion_area.size > 0:
                row["axial_mean_CO2_conversion"] = float(np.mean(conversion_area))
                row["axial_max_CO2_conversion"] = float(np.max(conversion_area))
            if residual_rows:
                row["final_residual_norm_inf"] = float(residual_rows[-1]["residual_norm_inf"])
                row["residual_evaluations_logged"] = int(float(residual_rows[-1]["residual_evaluation"]))

            full_1d = metadata.get("full_1d", {}) if isinstance(metadata, dict) else {}
            if isinstance(full_1d, dict):
                one_d_outlet_temperature = full_1d.get("outlet_temperature_K")
                one_d_outlet_conversion = full_1d.get("outlet_CO2_conversion")
                if isinstance(one_d_outlet_temperature, (int, float)):
                    row["one_d_outlet_temperature_K"] = float(one_d_outlet_temperature)
                if isinstance(one_d_outlet_conversion, (int, float)):
                    row["one_d_outlet_CO2_conversion"] = float(one_d_outlet_conversion)

            if np.isfinite(float(row["outlet_temperature_area_mean_K"])) and np.isfinite(float(row["one_d_outlet_temperature_K"])):
                row["delta_outlet_temperature_vs_1d_K"] = float(row["outlet_temperature_area_mean_K"]) - float(row["one_d_outlet_temperature_K"])
            if np.isfinite(float(row["outlet_CO2_conversion"])) and np.isfinite(float(row["one_d_outlet_CO2_conversion"])):
                row["delta_outlet_CO2_conversion_vs_1d"] = float(row["outlet_CO2_conversion"]) - float(row["one_d_outlet_CO2_conversion"])

            print(
                "Case diagnostics: "
                f"X_CO2,out(area)={float(row['outlet_CO2_conversion']):.6f}, "
                f"X_CO2,mean(area)={float(row['axial_mean_CO2_conversion']):.6f}, "
                f"X_CO2,max(area)={float(row['axial_max_CO2_conversion']):.6f}, "
                f"T_out,area={float(row['outlet_temperature_area_mean_K']):.2f} K, "
                f"T_out,center={float(row['outlet_temperature_centerline_K']):.2f} K, "
                f"T_mean,area={float(row['axial_mean_temperature_area_mean_K']):.2f} K, "
                f"T_mean,center={float(row['axial_mean_temperature_centerline_K']):.2f} K, "
                f"T_max,area={float(row['axial_max_temperature_area_mean_K']):.2f} K, "
                f"T_max,center={float(row['axial_max_temperature_centerline_K']):.2f} K"
            )
            if np.isfinite(float(row["delta_outlet_CO2_conversion_vs_1d"])) and np.isfinite(float(row["delta_outlet_temperature_vs_1d_K"])):
                print(
                    "Case diagnostics vs 1D: "
                    f"dX_out={float(row['delta_outlet_CO2_conversion_vs_1d']):+.6f}, "
                    f"dT_out={float(row['delta_outlet_temperature_vs_1d_K']):+.2f} K"
                )

        summary_rows.append(row)
        if interrupted:
            break

    summary_csv = comparison_root / "method_comparison_summary.csv"
    if "comparison_summary_csv" in requested_comparison_outputs:
        _write_csv(summary_csv, summary_rows)

    comparison_plot = comparison_root / "method_comparison_profiles_and_convergence.png"
    if "comparison_profiles_plot" in requested_comparison_outputs:
        _plot_method_comparisons(method_series, comparison_plot)

    print(f"Methods comparison root: {workflow_root}")
    if "comparison_summary_csv" in requested_comparison_outputs:
        print(f"Comparison summary: {summary_csv}")
    if "comparison_profiles_plot" in requested_comparison_outputs:
        print(f"Comparison plot: {comparison_plot}")
    if interrupted:
        print("Methods comparison interrupted by user; wrote partial comparison artifacts.")

    return {
        "workflow_root": str(workflow_root),
        "methods_root": str(methods_root),
        "comparison_root": str(comparison_root),
        "comparison_summary_csv": str(summary_csv) if summary_csv.exists() else "",
        "comparison_plot": str(comparison_plot) if comparison_plot.exists() else "",
    }


__all__ = ["run_normal_methods_comparison_workflow"]
