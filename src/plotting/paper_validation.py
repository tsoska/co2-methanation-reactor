from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")


def _load_csv_columns(csv_path: Path) -> Dict[str, np.ndarray]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        columns = {name: [] for name in reader.fieldnames}
        for row in reader:
            for name in reader.fieldnames:
                value = row.get(name, "")
                try:
                    columns[name].append(float(value))
                except (TypeError, ValueError):
                    columns[name].append(np.nan)
    return {key: np.asarray(values, dtype=float) for key, values in columns.items()}


def _first_present(candidates: Iterable[str], columns: Dict[str, np.ndarray]) -> Optional[str]:
    lowered = {key.lower(): key for key in columns}
    for candidate in candidates:
        key = lowered.get(candidate.lower())
        if key is not None:
            return key
    return None


def _resolve_xy(
    columns: Dict[str, np.ndarray],
    x_candidates: Iterable[str],
    y_candidates: Iterable[str],
) -> Optional[Tuple[np.ndarray, np.ndarray, str, str]]:
    x_name = _first_present(x_candidates, columns)
    y_name = _first_present(y_candidates, columns)
    if x_name is None or y_name is None:
        return None
    x_values = np.asarray(columns[x_name], dtype=float)
    y_values = np.asarray(columns[y_name], dtype=float)
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    if not np.any(finite):
        return None
    return x_values[finite], y_values[finite], x_name, y_name


def _plot_overlay(
    axis,
    x_sim: np.ndarray,
    y_sim: np.ndarray,
    x_paper: Optional[np.ndarray],
    y_paper: Optional[np.ndarray],
    xlabel: str,
    ylabel: str,
):
    axis.plot(x_sim, y_sim, linewidth=2.2, label="Simulation")
    if x_paper is not None and y_paper is not None:
        axis.scatter(x_paper, y_paper, s=26.0, marker="o", alpha=0.9, label="Paper (digitized)")
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.3)
    axis.legend()


def save_paper_validation_overlays(
    run_dir: Path,
    output_dir: Optional[Path] = None,
    paper_axial_csv: Optional[Path] = None,
    paper_radial_peak_csv: Optional[Path] = None,
    paper_radial_outlet_csv: Optional[Path] = None,
) -> Dict[str, Path]:
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    output_dir = Path(output_dir) if output_dir is not None else run_dir / "data" / "comparison" / "paper_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    axial_sim = _load_csv_columns(run_dir / "data" / "2-d" / "validation" / "axial_centerline_profiles.csv")
    radial_peak_sim = _load_csv_columns(run_dir / "data" / "2-d" / "validation" / "radial_profile_at_peak_temperature.csv")
    radial_outlet_sim = _load_csv_columns(run_dir / "data" / "2-d" / "validation" / "radial_profile_at_outlet.csv")

    axial_paper = _load_csv_columns(Path(paper_axial_csv)) if paper_axial_csv else None
    radial_peak_paper = _load_csv_columns(Path(paper_radial_peak_csv)) if paper_radial_peak_csv else None
    radial_outlet_paper = _load_csv_columns(Path(paper_radial_outlet_csv)) if paper_radial_outlet_csv else None

    paths: Dict[str, Path] = {}

    axial_fig, axial_axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    axial_temp_paper = None
    axial_conv_paper = None
    if axial_paper is not None:
        axial_temp_paper = _resolve_xy(
            axial_paper,
            x_candidates=["z_m", "z", "axial_position_m"],
            y_candidates=["temperature_K", "temperature", "T_K", "T"],
        )
        axial_conv_paper = _resolve_xy(
            axial_paper,
            x_candidates=["z_m", "z", "axial_position_m"],
            y_candidates=["local_conversion_CO2", "conversion_CO2", "X_CO2", "co2_conversion"],
        )
    _plot_overlay(
        axial_axes[0],
        np.asarray(axial_sim["z_m"], dtype=float),
        np.asarray(axial_sim["temperature_centerline_K"], dtype=float),
        None if axial_temp_paper is None else axial_temp_paper[0],
        None if axial_temp_paper is None else axial_temp_paper[1],
        xlabel="Axial position z [m]",
        ylabel="Centerline temperature [K]",
    )
    _plot_overlay(
        axial_axes[1],
        np.asarray(axial_sim["z_m"], dtype=float),
        np.asarray(axial_sim["local_conversion_centerline_CO2"], dtype=float),
        None if axial_conv_paper is None else axial_conv_paper[0],
        None if axial_conv_paper is None else axial_conv_paper[1],
        xlabel="Axial position z [m]",
        ylabel="Centerline CO2 conversion [-]",
    )
    axial_path = output_dir / "axial_centerline_overlay.png"
    axial_fig.savefig(axial_path, dpi=180)
    plt.close(axial_fig)
    paths["axial_overlay"] = axial_path

    radial_peak_fig, radial_peak_axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    radial_peak_temp_paper = None
    radial_peak_conv_paper = None
    if radial_peak_paper is not None:
        radial_peak_temp_paper = _resolve_xy(
            radial_peak_paper,
            x_candidates=["r_m", "r", "radial_position_m"],
            y_candidates=["temperature_K", "temperature", "T_K", "T"],
        )
        radial_peak_conv_paper = _resolve_xy(
            radial_peak_paper,
            x_candidates=["r_m", "r", "radial_position_m"],
            y_candidates=["local_conversion_CO2", "conversion_CO2", "X_CO2", "co2_conversion"],
        )
    _plot_overlay(
        radial_peak_axes[0],
        np.asarray(radial_peak_sim["r_m"], dtype=float),
        np.asarray(radial_peak_sim["temperature_K"], dtype=float),
        None if radial_peak_temp_paper is None else radial_peak_temp_paper[0],
        None if radial_peak_temp_paper is None else radial_peak_temp_paper[1],
        xlabel="Radial position r [m]",
        ylabel="Temperature at peak-z [K]",
    )
    _plot_overlay(
        radial_peak_axes[1],
        np.asarray(radial_peak_sim["r_m"], dtype=float),
        np.asarray(radial_peak_sim["local_conversion_CO2"], dtype=float),
        None if radial_peak_conv_paper is None else radial_peak_conv_paper[0],
        None if radial_peak_conv_paper is None else radial_peak_conv_paper[1],
        xlabel="Radial position r [m]",
        ylabel="Local CO2 conversion at peak-z [-]",
    )
    radial_peak_path = output_dir / "radial_peak_overlay.png"
    radial_peak_fig.savefig(radial_peak_path, dpi=180)
    plt.close(radial_peak_fig)
    paths["radial_peak_overlay"] = radial_peak_path

    radial_out_fig, radial_out_axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    radial_out_temp_paper = None
    radial_out_conv_paper = None
    if radial_outlet_paper is not None:
        radial_out_temp_paper = _resolve_xy(
            radial_outlet_paper,
            x_candidates=["r_m", "r", "radial_position_m"],
            y_candidates=["temperature_K", "temperature", "T_K", "T"],
        )
        radial_out_conv_paper = _resolve_xy(
            radial_outlet_paper,
            x_candidates=["r_m", "r", "radial_position_m"],
            y_candidates=["local_conversion_CO2", "conversion_CO2", "X_CO2", "co2_conversion"],
        )
    _plot_overlay(
        radial_out_axes[0],
        np.asarray(radial_outlet_sim["r_m"], dtype=float),
        np.asarray(radial_outlet_sim["temperature_K"], dtype=float),
        None if radial_out_temp_paper is None else radial_out_temp_paper[0],
        None if radial_out_temp_paper is None else radial_out_temp_paper[1],
        xlabel="Radial position r [m]",
        ylabel="Temperature at outlet [K]",
    )
    _plot_overlay(
        radial_out_axes[1],
        np.asarray(radial_outlet_sim["r_m"], dtype=float),
        np.asarray(radial_outlet_sim["local_conversion_CO2"], dtype=float),
        None if radial_out_conv_paper is None else radial_out_conv_paper[0],
        None if radial_out_conv_paper is None else radial_out_conv_paper[1],
        xlabel="Radial position r [m]",
        ylabel="Local CO2 conversion at outlet [-]",
    )
    radial_out_path = output_dir / "radial_outlet_overlay.png"
    radial_out_fig.savefig(radial_out_path, dpi=180)
    plt.close(radial_out_fig)
    paths["radial_outlet_overlay"] = radial_out_path

    return paths


__all__ = ["save_paper_validation_overlays"]
