from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
import numpy as np

from ..chemistry import MixtureState, SpeciesCatalog, RGAS
from settings.conditions.zhang2020_conditions import RUN_WORKFLOW_CONFIG_ZHANG2020

matplotlib.use("Agg")


def _read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def _read_single_row(csv_path: Path, location: str) -> Dict[str, float]:
    for row in _read_csv_rows(csv_path):
        if str(row.get("location", "")).strip().lower() == location.lower():
            return {key: float(value) if key != "location" else value for key, value in row.items()}
    raise ValueError(f"Location '{location}' not found in {csv_path}")


def _load_numeric_series(rows: Iterable[Dict[str, str]], x_key: str, y_key: str) -> Tuple[np.ndarray, np.ndarray]:
    x_vals: List[float] = []
    y_vals: List[float] = []
    for row in rows:
        try:
            x_vals.append(float(row[x_key]))
            y_vals.append(float(row[y_key]))
        except (KeyError, TypeError, ValueError):
            continue
    x = np.asarray(x_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    order = np.argsort(x)
    return x[order], y[order]


def _interp_with_nan(x_target: np.ndarray, x_ref: np.ndarray, y_ref: np.ndarray) -> np.ndarray:
    if x_ref.size < 2 or y_ref.size < 2:
        return np.full_like(x_target, np.nan, dtype=float)
    y_interp = np.interp(x_target, x_ref, y_ref)
    mask = (x_target < np.min(x_ref)) | (x_target > np.max(x_ref))
    y_interp = np.asarray(y_interp, dtype=float)
    y_interp[mask] = np.nan
    return y_interp


def _write_csv(path: Path, rows: List[Dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            handle.write("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _model_cases() -> List[Dict[str, object]]:
    return [
        {
            "model_tag": "MODEL_A",
            "kinetics_model_name": "zhang_a",
            "zhang_temperature_override_K": None,
            "zhang_apply_author_scaling": True,
        },
        {
            "model_tag": "MODEL_B",
            "kinetics_model_name": "zhang_b",
            "zhang_temperature_override_K": 623.0,
            "zhang_apply_author_scaling": True,
        },
        {
            "model_tag": "MODEL_C",
            "kinetics_model_name": "zhang_c",
            "zhang_temperature_override_K": 623.0,
            "zhang_apply_author_scaling": True,
        },
    ]


def _compute_state_density_velocity(
    pressure_bar: float,
    temperature_K: float,
    mole_fractions: Dict[str, float],
    total_molar_flow_mol_s: float,
    cross_section_area_m2: float,
) -> Tuple[float, float]:
    catalog = SpeciesCatalog.methanation()
    state = MixtureState(
        pressure_Pa=float(pressure_bar) * 1.0e5,
        temperature_K=float(temperature_K),
        mole_fractions=mole_fractions,
    )
    properties = catalog.mixture_properties(state)
    volumetric_flow_m3_s = max(float(total_molar_flow_mol_s), 1e-30) * RGAS * float(temperature_K) / (float(pressure_bar) * 1.0e5)
    velocity_m_s = volumetric_flow_m3_s / max(cross_section_area_m2, 1e-30)
    return float(properties.density_kg_per_m3), float(velocity_m_s)


def run_zhang2020_detailed_validation(
    validation_root: Path = Path("validation_sources") / "zhang2020",
    results_root: Path = Path("results") / "zhang2020_models",
) -> Dict[str, Path]:
    import matplotlib.pyplot as plt
    from ..main.workflow import run_reactor_workflow

    validation_root = Path(validation_root)
    reference_root = validation_root / "reference_data"
    generated_root = validation_root / "generated"
    axial_out_dir = generated_root / "axial_profiles"
    plot_out_dir = generated_root / "plots"
    global_out_dir = generated_root / "global"
    axial_out_dir.mkdir(parents=True, exist_ok=True)
    plot_out_dir.mkdir(parents=True, exist_ok=True)
    global_out_dir.mkdir(parents=True, exist_ok=True)

    fig6_path = reference_root / "digitized_graphs" / "zhang2020_fig6_central_axis_temperature_values.csv"
    if not fig6_path.exists():
        fig6_path = reference_root / "digitized_graphs" / "zhang2020_fig6_central_axis_temperature.csv"

    fig11_path = reference_root / "digitized_graphs" / "zhang2020_fig11_carbon_conversion.csv"

    io_table_path = reference_root / "outputs" / "zhang2020_inlet_outlet_gas_properties.csv"
    if not io_table_path.exists():
        io_table_path = reference_root / "experimental" / "zhang2020_inlet_outlet_gas_properties.csv"

    fig6_rows = _read_csv_rows(fig6_path)
    fig11_rows = _read_csv_rows(fig11_path)
    exp_outlet = _read_single_row(io_table_path, "outlet")

    case_summaries: List[Dict[str, float | str]] = []
    outlet_comparison_rows: List[Dict[str, float | str]] = []
    generated_files: Dict[str, Path] = {}

    for case in _model_cases():
        model_tag = str(case["model_tag"])
        kinetics_model_name = str(case["kinetics_model_name"])
        zhang_temperature_override_K = case["zhang_temperature_override_K"]
        zhang_apply_author_scaling = bool(case["zhang_apply_author_scaling"])

        cfg = RUN_WORKFLOW_CONFIG_ZHANG2020
        updated_kinetics = replace(
            cfg.kinetics,
            model_name=kinetics_model_name,
            zhang_temperature_override_K=zhang_temperature_override_K,
            zhang_apply_author_scaling=zhang_apply_author_scaling,
        )
        updated_output = replace(
            cfg.output,
            results_root=Path(results_root) / model_tag.lower(),
            write_plots=True,
            run_2d=True,
            run_1d=True,
        )
        updated_source_validation = replace(cfg.source_validation, enabled=False, source_name=None)
        run_cfg = replace(cfg, kinetics=updated_kinetics, output=updated_output, source_validation=updated_source_validation)
        metadata = run_reactor_workflow(run_cfg)

        run_root = Path(str(metadata["run_root"]))
        sim_axial_path = run_root / "data" / "2-d" / "validation" / "axial_centerline_profiles.csv"
        sim_1d_axial_path = run_root / "data" / "1-d" / "axial_profiles" / "full1d_axial_profiles.csv"

        sim_rows = _read_csv_rows(sim_axial_path)
        sim_z, sim_temp_centerline = _load_numeric_series(sim_rows, "z_m", "temperature_centerline_K")
        _, sim_temp_area = _load_numeric_series(sim_rows, "z_m", "temperature_area_mean_K")
        _, sim_conv_area = _load_numeric_series(sim_rows, "z_m", "area_mean_conversion_CO2")

        model_rows = [row for row in fig6_rows if str(row.get("subplot_model", "")).strip().upper() == model_tag]
        gas_rows = [row for row in model_rows if str(row.get("curve", "")).strip().lower().startswith("gas")]
        catalyst_rows = [row for row in model_rows if str(row.get("curve", "")).strip().lower().startswith("catalyst")]
        z_gas, t_gas = _load_numeric_series(gas_rows, "z_m", "temperature_K")
        z_cat, t_cat = _load_numeric_series(catalyst_rows, "z_m", "temperature_K")

        ref_gas_interp = _interp_with_nan(sim_z, z_gas, t_gas)
        ref_cat_interp = _interp_with_nan(sim_z, z_cat, t_cat)

        z_conv_ref, conv_ref_pct = _load_numeric_series(fig11_rows, "z_m", "carbon_conversion_percent")
        ref_conv_interp_pct = _interp_with_nan(sim_z, z_conv_ref, conv_ref_pct) if model_tag == "MODEL_A" else np.full_like(sim_z, np.nan)
        sim_conv_pct = 100.0 * sim_conv_area

        detailed_rows: List[Dict[str, float | str]] = []
        for index in range(sim_z.size):
            detailed_rows.append(
                {
                    "model": model_tag,
                    "run_root": str(run_root),
                    "z_m": float(sim_z[index]),
                    "sim_temperature_centerline_K": float(sim_temp_centerline[index]),
                    "sim_temperature_area_mean_K": float(sim_temp_area[index]),
                    "sim_conversion_area_mean_percent": float(sim_conv_pct[index]),
                    "ref_cfd_gas_temperature_K": float(ref_gas_interp[index]) if np.isfinite(ref_gas_interp[index]) else np.nan,
                    "ref_cfd_catalyst_temperature_K": float(ref_cat_interp[index]) if np.isfinite(ref_cat_interp[index]) else np.nan,
                    "delta_centerline_minus_ref_cfd_gas_K": float(sim_temp_centerline[index] - ref_gas_interp[index]) if np.isfinite(ref_gas_interp[index]) else np.nan,
                    "delta_area_minus_ref_cfd_catalyst_K": float(sim_temp_area[index] - ref_cat_interp[index]) if np.isfinite(ref_cat_interp[index]) else np.nan,
                    "ref_exp_or_fig11_carbon_conversion_percent": float(ref_conv_interp_pct[index]) if np.isfinite(ref_conv_interp_pct[index]) else np.nan,
                    "delta_conversion_percent": float(sim_conv_pct[index] - ref_conv_interp_pct[index]) if np.isfinite(ref_conv_interp_pct[index]) else np.nan,
                }
            )

        detailed_csv = axial_out_dir / f"{model_tag.lower()}_axial_profile_validation.csv"
        _write_csv(detailed_csv, detailed_rows)
        generated_files[f"{model_tag.lower()}_axial_csv"] = detailed_csv

        mae_gas = float(np.nanmean(np.abs(sim_temp_centerline - ref_gas_interp))) if np.any(np.isfinite(ref_gas_interp)) else np.nan
        mae_cat = float(np.nanmean(np.abs(sim_temp_area - ref_cat_interp))) if np.any(np.isfinite(ref_cat_interp)) else np.nan
        mae_conv = float(np.nanmean(np.abs(sim_conv_pct - ref_conv_interp_pct))) if np.any(np.isfinite(ref_conv_interp_pct)) else np.nan
        case_summaries.append(
            {
                "model": model_tag,
                "run_root": str(run_root),
                "kinetics_model_name": kinetics_model_name,
                "zhang_temperature_override_K": float(zhang_temperature_override_K) if zhang_temperature_override_K is not None else np.nan,
                "mae_temperature_vs_cfd_gas_K": mae_gas,
                "mae_temperature_vs_cfd_catalyst_K": mae_cat,
                "mae_conversion_vs_fig11_percent": mae_conv,
                "outlet_temperature_1d_K": float(metadata["full_1d"]["outlet_temperature_K"]),
                "outlet_conversion_1d_percent": float(metadata["full_1d"]["outlet_CO2_conversion"] * 100.0),
            }
        )

        sim1d_rows = _read_csv_rows(sim_1d_axial_path)
        outlet = sim1d_rows[-1]
        mole_fracs_out = {
            "CO2": float(outlet["x_CO2"]),
            "H2": float(outlet["x_H2"]),
            "CH4": float(outlet["x_CH4"]),
            "H2O": float(outlet["x_H2O"]),
            "N2": float(outlet["x_N2"]),
        }
        total_molar_flow_out = float(outlet["F_CO2_mol_s"]) + float(outlet["F_H2_mol_s"]) + float(outlet["F_CH4_mol_s"]) + float(outlet["F_H2O_mol_s"]) + float(outlet["F_N2_mol_s"])
        density_out, velocity_out = _compute_state_density_velocity(
            pressure_bar=float(outlet["pressure_bar"]),
            temperature_K=float(outlet["temperature_K"]),
            mole_fractions=mole_fracs_out,
            total_molar_flow_mol_s=total_molar_flow_out,
            cross_section_area_m2=float(np.pi * (run_cfg.geometry.diameter_m ** 2) / 4.0),
        )

        outlet_props = {
            "density_kg_m3": density_out,
            "velocity_m_s": velocity_out,
            "temperature_K": float(outlet["temperature_K"]),
            "x_CH4": mole_fracs_out["CH4"],
            "x_H2O": mole_fracs_out["H2O"],
            "x_CO2": mole_fracs_out["CO2"],
            "x_H2": mole_fracs_out["H2"],
            "x_N2": mole_fracs_out["N2"],
        }
        for key, sim_value in outlet_props.items():
            exp_value = float(exp_outlet[key])
            outlet_comparison_rows.append(
                {
                    "model": model_tag,
                    "property": key,
                    "experimental_outlet": exp_value,
                    "simulated_outlet": float(sim_value),
                    "absolute_error": float(sim_value - exp_value),
                    "relative_error_percent": float(100.0 * (sim_value - exp_value) / exp_value) if abs(exp_value) > 1e-30 else np.nan,
                }
            )

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
        axes[0].plot(sim_z, sim_temp_centerline, linewidth=2.2, label="Simulation centerline")
        axes[0].plot(sim_z, sim_temp_area, linewidth=2.0, linestyle="--", label="Simulation area-mean")
        if np.any(np.isfinite(ref_gas_interp)):
            axes[0].plot(sim_z, ref_gas_interp, linewidth=1.8, label="Reference CFD gas (digitized)")
        if np.any(np.isfinite(ref_cat_interp)):
            axes[0].plot(sim_z, ref_cat_interp, linewidth=1.8, label="Reference CFD catalyst (digitized)")
        axes[0].set_xlabel("Axial position z [m]")
        axes[0].set_ylabel("Temperature [K]")
        axes[0].set_title(f"{model_tag} axial temperature validation")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        axes[1].plot(sim_z, sim_conv_pct, linewidth=2.2, label="Simulation conversion (area-mean)")
        if np.any(np.isfinite(ref_conv_interp_pct)):
            axes[1].plot(sim_z, ref_conv_interp_pct, linewidth=1.8, label="Reference conversion (digitized fig11)")
        axes[1].set_xlabel("Axial position z [m]")
        axes[1].set_ylabel("CO2 conversion [%]")
        axes[1].set_title(f"{model_tag} axial conversion validation")
        axes[1].grid(alpha=0.3)
        axes[1].legend()

        plot_path = plot_out_dir / f"{model_tag.lower()}_axial_validation.png"
        fig.savefig(plot_path, dpi=180)
        plt.close(fig)
        generated_files[f"{model_tag.lower()}_plot"] = plot_path

    global_summary_csv = global_out_dir / "zhang2020_model_global_summary.csv"
    _write_csv(global_summary_csv, case_summaries)
    generated_files["global_summary_csv"] = global_summary_csv

    outlet_comp_csv = global_out_dir / "zhang2020_outlet_experimental_vs_simulation.csv"
    _write_csv(outlet_comp_csv, outlet_comparison_rows)
    generated_files["outlet_comparison_csv"] = outlet_comp_csv

    return generated_files


__all__ = ["run_zhang2020_detailed_validation"]
