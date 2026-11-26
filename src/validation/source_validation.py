from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from ..plotting.paper_validation import save_paper_validation_overlays


@dataclass(frozen=True)
class ValidationSourceSpec:
    name: str
    source_dir: Path
    manifest_path: Path
    description: str
    paper_axial_csv: Optional[Path]
    paper_radial_peak_csv: Optional[Path]
    paper_radial_outlet_csv: Optional[Path]
    payload: Dict[str, object]


def _optional_path(source_dir: Path, value: object) -> Optional[Path]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return source_dir / text


def load_validation_source_spec(source_name: str, source_root: Path = Path("validation_sources")) -> ValidationSourceSpec:
    source_root = Path(source_root)
    source_dir = source_root / source_name
    manifest_path = source_dir / "source_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Validation source manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    paper_data = payload.get("paper_data", {})
    return ValidationSourceSpec(
        name=str(payload.get("name", source_name)),
        source_dir=source_dir,
        manifest_path=manifest_path,
        description=str(payload.get("description", "")),
        paper_axial_csv=_optional_path(source_dir, paper_data.get("axial_csv")),
        paper_radial_peak_csv=_optional_path(source_dir, paper_data.get("radial_peak_csv")),
        paper_radial_outlet_csv=_optional_path(source_dir, paper_data.get("radial_outlet_csv")),
        payload=payload,
    )


def _read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def _to_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _load_xy(rows: Iterable[Dict[str, str]], x_key: str, y_key: str) -> Tuple[np.ndarray, np.ndarray]:
    x_values: List[float] = []
    y_values: List[float] = []
    for row in rows:
        x_val = _to_float(row.get(x_key))
        y_val = _to_float(row.get(y_key))
        if np.isfinite(x_val) and np.isfinite(y_val):
            x_values.append(x_val)
            y_values.append(y_val)
    if not x_values:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    order = np.argsort(x)
    return x[order], y[order]


def _interp(x_target: np.ndarray, x_ref: np.ndarray, y_ref: np.ndarray) -> np.ndarray:
    if x_ref.size < 2 or y_ref.size < 2:
        return np.full_like(x_target, np.nan)
    y = np.interp(x_target, x_ref, y_ref)
    outside = (x_target < x_ref.min()) | (x_target > x_ref.max())
    y[outside] = np.nan
    return y


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _extract_model_tag(spec: ValidationSourceSpec, kinetics_model_name: str) -> Optional[str]:
    model_cases = spec.payload.get("model_cases", {})
    if not isinstance(model_cases, dict):
        return None
    for tag, info in model_cases.items():
        if isinstance(info, dict) and str(info.get("kinetics_model_name", "")).strip().lower() == kinetics_model_name.strip().lower():
            return str(tag)
    return None


def _generate_run_level_paper_comparisons(
    run_dir: Path,
    spec: ValidationSourceSpec,
    output_dir: Path,
    kinetics_model_name: Optional[str],
) -> Dict[str, Path]:
    import matplotlib.pyplot as plt

    outputs: Dict[str, Path] = {}
    if spec.name.lower() != "zhang2020":
        return outputs

    model_tag = _extract_model_tag(spec, kinetics_model_name or "")
    if not model_tag:
        return outputs

    ref_data = spec.payload.get("reference_data", {})
    if not isinstance(ref_data, dict):
        return outputs

    digitized_section = ref_data.get("digitized_graphs", {}) if isinstance(ref_data.get("digitized_graphs", {}), dict) else {}
    outputs_section = ref_data.get("outputs", {}) if isinstance(ref_data.get("outputs", {}), dict) else {}

    fig6_rel = (
        ref_data.get("digitized_fig6_axial_temperature_csv")
        or digitized_section.get("fig6_axial_temperature_csv")
        or digitized_section.get("legacy_fig6_axial_temperature_csv")
    )
    fig11_rel = (
        ref_data.get("digitized_fig11_conversion_csv")
        or digitized_section.get("fig11_conversion_csv")
    )
    exp_io_rel = (
        ref_data.get("experimental_inlet_outlet_table_csv")
        or outputs_section.get("inlet_outlet_gas_properties_csv")
    )

    if not fig6_rel or not exp_io_rel:
        return outputs

    fig6_path = spec.source_dir / str(fig6_rel)
    fig11_path = spec.source_dir / str(fig11_rel) if fig11_rel else None
    exp_io_path = spec.source_dir / str(exp_io_rel)
    if not fig6_path.exists() or not exp_io_path.exists():
        return outputs

    sim_axial_path = run_dir / "data" / "2-d" / "validation" / "axial_centerline_profiles.csv"
    sim_1d_path = run_dir / "data" / "1-d" / "axial_profiles" / "full1d_axial_profiles.csv"
    if not sim_axial_path.exists() or not sim_1d_path.exists():
        return outputs

    sim_axial_rows = _read_csv_rows(sim_axial_path)
    sim_1d_rows = _read_csv_rows(sim_1d_path)
    fig6_rows = _read_csv_rows(fig6_path)
    fig11_rows = _read_csv_rows(fig11_path) if fig11_path is not None and fig11_path.exists() else []
    exp_io_rows = _read_csv_rows(exp_io_path)

    sim_z, sim_temp_centerline = _load_xy(sim_axial_rows, "z_m", "temperature_centerline_K")
    _, sim_temp_area = _load_xy(sim_axial_rows, "z_m", "temperature_area_mean_K")
    _, sim_conv_area = _load_xy(sim_axial_rows, "z_m", "area_mean_conversion_CO2")
    sim_conv_pct = 100.0 * sim_conv_area

    model_rows = [row for row in fig6_rows if str(row.get("subplot_model", "")).strip().upper() == model_tag]
    gas_rows = [row for row in model_rows if str(row.get("curve", "")).strip().lower().startswith("gas")]
    catalyst_rows = [row for row in model_rows if str(row.get("curve", "")).strip().lower().startswith("catalyst")]
    z_gas, t_gas = _load_xy(gas_rows, "z_m", "temperature_K")
    z_cat, t_cat = _load_xy(catalyst_rows, "z_m", "temperature_K")
    ref_gas = _interp(sim_z, z_gas, t_gas)
    ref_cat = _interp(sim_z, z_cat, t_cat)

    z_conv_ref, conv_ref = _load_xy(fig11_rows, "z_m", "carbon_conversion_percent")
    ref_conv = _interp(sim_z, z_conv_ref, conv_ref) if (model_tag == "MODEL_A" and z_conv_ref.size > 1) else np.full_like(sim_z, np.nan)

    detailed_rows: List[Dict[str, object]] = []
    for idx in range(sim_z.size):
        detailed_rows.append(
            {
                "model_tag": model_tag,
                "z_m": float(sim_z[idx]),
                "sim_temperature_centerline_K": float(sim_temp_centerline[idx]),
                "sim_temperature_area_mean_K": float(sim_temp_area[idx]),
                "sim_conversion_area_mean_percent": float(sim_conv_pct[idx]),
                "paper_cfd_gas_temperature_K": float(ref_gas[idx]) if np.isfinite(ref_gas[idx]) else np.nan,
                "paper_cfd_catalyst_temperature_K": float(ref_cat[idx]) if np.isfinite(ref_cat[idx]) else np.nan,
                "paper_conversion_percent": float(ref_conv[idx]) if np.isfinite(ref_conv[idx]) else np.nan,
                "delta_centerline_vs_cfd_gas_K": float(sim_temp_centerline[idx] - ref_gas[idx]) if np.isfinite(ref_gas[idx]) else np.nan,
                "delta_area_vs_cfd_catalyst_K": float(sim_temp_area[idx] - ref_cat[idx]) if np.isfinite(ref_cat[idx]) else np.nan,
                "delta_conversion_percent": float(sim_conv_pct[idx] - ref_conv[idx]) if np.isfinite(ref_conv[idx]) else np.nan,
            }
        )
    detailed_csv = output_dir / "paper_axial_detailed_validation.csv"
    _write_csv(detailed_csv, detailed_rows)
    outputs["paper_axial_detailed_validation_csv"] = detailed_csv

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    axes[0].plot(sim_z, sim_temp_centerline, linewidth=2.2, label="Simulation centerline")
    axes[0].plot(sim_z, sim_temp_area, linewidth=2.0, linestyle="--", label="Simulation area-mean")
    if np.any(np.isfinite(ref_gas)):
        axes[0].plot(sim_z, ref_gas, linewidth=1.8, label="Paper CFD gas")
    if np.any(np.isfinite(ref_cat)):
        axes[0].plot(sim_z, ref_cat, linewidth=1.8, label="Paper CFD catalyst")
    axes[0].set_xlabel("Axial position z [m]")
    axes[0].set_ylabel("Temperature [K]")
    axes[0].set_title("Axial temperature: model vs paper")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(sim_z, sim_conv_pct, linewidth=2.2, label="Simulation conversion")
    if np.any(np.isfinite(ref_conv)):
        axes[1].plot(sim_z, ref_conv, linewidth=1.8, label="Paper conversion")
    axes[1].set_xlabel("Axial position z [m]")
    axes[1].set_ylabel("CO2 conversion [%]")
    axes[1].set_title("Axial conversion: model vs paper")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    axial_plot = output_dir / "paper_axial_temperature_conversion_comparison.png"
    fig.savefig(axial_plot, dpi=180)
    plt.close(fig)
    outputs["paper_axial_temperature_conversion_plot"] = axial_plot

    exp_out = None
    for row in exp_io_rows:
        if str(row.get("location", "")).strip().lower() == "outlet":
            exp_out = row
            break
    if exp_out is not None and sim_1d_rows:
        sim_out = sim_1d_rows[-1]
        compare_rows = []
        mapping = {
            "temperature_K": "temperature_K",
            "x_CH4": "x_CH4",
            "x_H2O": "x_H2O",
            "x_CO2": "x_CO2",
            "x_H2": "x_H2",
            "x_N2": "x_N2",
        }
        for exp_key, sim_key in mapping.items():
            exp_val = _to_float(exp_out.get(exp_key))
            sim_val = _to_float(sim_out.get(sim_key))
            compare_rows.append(
                {
                    "property": exp_key,
                    "paper_outlet": exp_val,
                    "model_outlet": sim_val,
                    "absolute_error": sim_val - exp_val,
                    "relative_error_percent": 100.0 * (sim_val - exp_val) / exp_val if np.isfinite(exp_val) and abs(exp_val) > 1e-30 else np.nan,
                }
            )
        outlet_csv = output_dir / "paper_outlet_vs_model_comparison.csv"
        _write_csv(outlet_csv, compare_rows)
        outputs["paper_outlet_vs_model_csv"] = outlet_csv

        props = [row["property"] for row in compare_rows]
        paper_vals = np.asarray([_to_float(row["paper_outlet"]) for row in compare_rows], dtype=float)
        sim_vals = np.asarray([_to_float(row["model_outlet"]) for row in compare_rows], dtype=float)
        idx = np.arange(len(props), dtype=float)
        width = 0.38
        fig2, ax2 = plt.subplots(1, 1, figsize=(10.5, 4.6), constrained_layout=True)
        ax2.bar(idx - width / 2.0, paper_vals, width=width, label="Paper outlet")
        ax2.bar(idx + width / 2.0, sim_vals, width=width, label="Model outlet")
        ax2.set_xticks(idx)
        ax2.set_xticklabels(props, rotation=30, ha="right")
        ax2.set_ylabel("Value")
        ax2.set_title("Outlet properties: model vs paper")
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend()
        outlet_plot = output_dir / "paper_outlet_vs_model_comparison.png"
        fig2.savefig(outlet_plot, dpi=180)
        plt.close(fig2)
        outputs["paper_outlet_vs_model_plot"] = outlet_plot

    return outputs


def run_source_validation(
    run_dir: Path,
    source_name: str,
    source_root: Path = Path("validation_sources"),
    output_subdir: str = "source_validation",
    write_validation_plots: bool = True,
    kinetics_model_name: str | None = None,
) -> Dict[str, Path]:
    spec = load_validation_source_spec(source_name=source_name, source_root=source_root)
    output_dir = Path(run_dir) / "data" / "comparison" / output_subdir / spec.name
    generated: Dict[str, Path] = {}
    if write_validation_plots:
        generated.update(
            save_paper_validation_overlays(
                run_dir=Path(run_dir),
                output_dir=output_dir,
                paper_axial_csv=spec.paper_axial_csv,
                paper_radial_peak_csv=spec.paper_radial_peak_csv,
                paper_radial_outlet_csv=spec.paper_radial_outlet_csv,
            )
        )
        generated.update(
            _generate_run_level_paper_comparisons(
                run_dir=Path(run_dir),
                spec=spec,
                output_dir=output_dir,
                kinetics_model_name=kinetics_model_name,
            )
        )
    generated["source_manifest"] = spec.manifest_path
    return generated


__all__ = ["ValidationSourceSpec", "load_validation_source_spec", "run_source_validation"]
