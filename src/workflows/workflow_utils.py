from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def full_2d_rows(result):
    rows = []
    for index, z in enumerate(np.asarray(result.z_m)):
        row = {
            "z_m": float(z),
            "temperature_area_mean_K": float(result.area_mean_temperature_K[index]),
            "pressure_bar": float(result.pressure_bar[index]),
            "CO2_conversion": float(result.conversion_CO2[index]),
            "CH4_selectivity": float(result.methane_selectivity[index]),
            "total_molar_flow_mol_s": float(result.total_molar_flow_mol_s[index]),
            "reaction_rate_area_mean_mol_m3_s": float(np.mean(result.reaction_rate_mol_m3_s[index])),
            "heat_release_area_mean_W_m3": float(np.mean(result.heat_release_W_m3[index])),
        }
        for species, values in result.area_mean_mole_fraction.items():
            row[f"x_{species}_area_mean"] = float(values[index])
        for species, values in result.area_mean_concentration_mol_m3.items():
            row[f"C_{species}_area_mean_mol_m3"] = float(values[index])
        rows.append(row)
    return rows


def full_1d_rows(result):
    rows = []
    for index, z in enumerate(np.asarray(result.z_m)):
        row = {
            "z_m": float(z),
            "temperature_K": float(result.temperature_K[index]),
            "pressure_bar": float(result.pressure_bar[index]),
            "CO2_conversion": float(result.conversion_CO2[index]),
            "CH4_selectivity": float(result.methane_selectivity[index]),
            "reaction_rate_mol_m3_s": float(result.reaction_rate_mol_per_m3_s[index]),
            "heat_release_W_m": float(result.heat_release_W_per_m[index]),
        }
        for species, values in result.mole_fractions.items():
            row[f"x_{species}"] = float(values[index])
        for species, values in result.molar_flows_mol_per_s.items():
            row[f"F_{species}_mol_s"] = float(values[index])
        rows.append(row)
    return rows


def taylor_outputs(result):
    return np.asarray(
        [
            result.area_mean_temperature_K[-1],
            result.pressure_bar[-1],
            result.conversion_CO2[-1],
            result.methane_selectivity[-1],
        ],
        dtype=float,
    )


def radial_centers_from_edges(r_edges: np.ndarray) -> np.ndarray:
    return 0.5 * (r_edges[:-1] + r_edges[1:])


def full_2d_axial_centerline_validation_rows(result):
    z_axis = np.asarray(result.z_m, dtype=float)
    temperature = np.asarray(result.temperature_K, dtype=float)
    local_conversion = np.asarray(result.local_conversion_CO2, dtype=float)
    reaction_rate = np.asarray(result.reaction_rate_mol_m3_s, dtype=float)
    rows = []
    for index, z in enumerate(z_axis):
        rows.append(
            {
                "z_m": float(z),
                "temperature_centerline_K": float(temperature[index, 0]),
                "temperature_area_mean_K": float(result.area_mean_temperature_K[index]),
                "local_conversion_centerline_CO2": float(local_conversion[index, 0]),
                "area_mean_conversion_CO2": float(result.conversion_CO2[index]),
                "reaction_rate_centerline_mol_m3_s": float(reaction_rate[index, 0]),
                "pressure_bar": float(result.pressure_bar[index]),
            }
        )
    return rows


def full_2d_radial_validation_rows(result, axial_index: int):
    z_axis = np.asarray(result.z_m, dtype=float)
    r_centers = radial_centers_from_edges(np.asarray(result.r_m, dtype=float))
    temperature = np.asarray(result.temperature_K, dtype=float)
    local_conversion = np.asarray(result.local_conversion_CO2, dtype=float)
    reaction_rate = np.asarray(result.reaction_rate_mol_m3_s, dtype=float)
    x_co2 = np.asarray(result.mole_fraction["CO2"], dtype=float)
    x_h2 = np.asarray(result.mole_fraction["H2"], dtype=float)
    x_ch4 = np.asarray(result.mole_fraction["CH4"], dtype=float)
    rows = []
    for radial_index, radius in enumerate(r_centers):
        rows.append(
            {
                "z_m": float(z_axis[axial_index]),
                "r_m": float(radius),
                "temperature_K": float(temperature[axial_index, radial_index]),
                "local_conversion_CO2": float(local_conversion[axial_index, radial_index]),
                "x_CO2": float(x_co2[axial_index, radial_index]),
                "x_H2": float(x_h2[axial_index, radial_index]),
                "x_CH4": float(x_ch4[axial_index, radial_index]),
                "reaction_rate_mol_m3_s": float(reaction_rate[axial_index, radial_index]),
            }
        )
    return rows


def fully_coupled_residual_rows(history: list[dict[str, float | int]]) -> list[dict[str, float | int]]:
    return [dict(row) for row in history]


def save_fully_coupled_residual_convergence_plot(
    history: list[dict[str, float | int]],
    output_path: Path,
) -> None:
    if not history:
        return
    evaluations = np.asarray([float(row.get("residual_evaluation", np.nan)) for row in history], dtype=float)
    residual_inf = np.asarray([float(row.get("residual_norm_inf", np.nan)) for row in history], dtype=float)
    residual_l2 = np.asarray([float(row.get("residual_norm_l2", np.nan)) for row in history], dtype=float)
    if evaluations.size == 0:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(8.4, 4.6), constrained_layout=True)
    ax.plot(evaluations, residual_inf, linewidth=2.2, label="Residual $||r||_\\infty$")
    if np.any(np.isfinite(residual_l2)):
        ax.plot(evaluations, residual_l2, linewidth=1.8, linestyle="--", label="Residual $||r||_2$")
    ax.set_yscale("log")
    ax.set_xlabel("Residual evaluations")
    ax.set_ylabel("Residual norm")
    ax.set_title("Fully coupled residual convergence")
    ax.grid(alpha=0.35)
    ax.legend()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def summarize_2d_result(result, *, trapezoid_integral) -> dict[str, float]:
    z_axis = np.asarray(result.z_m, dtype=float)
    temperature_area_mean = np.asarray(result.area_mean_temperature_K, dtype=float)
    conversion_area_mean = np.asarray(result.conversion_CO2, dtype=float)
    temperature_field = np.asarray(result.temperature_K, dtype=float)
    temperature_centerline = temperature_field[:, 0]
    length_effective = max(float(z_axis[-1] - z_axis[0]), 1.0e-30)

    axial_mean_temperature_area = float(trapezoid_integral(temperature_area_mean, z_axis) / length_effective)
    axial_mean_conversion = float(trapezoid_integral(conversion_area_mean, z_axis) / length_effective)
    axial_mean_temperature_centerline = float(trapezoid_integral(temperature_centerline, z_axis) / length_effective)

    return {
        "outlet_temperature_area_mean_K": float(temperature_area_mean[-1]),
        "outlet_temperature_centerline_K": float(temperature_centerline[-1]),
        "outlet_pressure_bar": float(result.pressure_bar[-1]),
        "outlet_CO2_conversion": float(conversion_area_mean[-1]),
        "outlet_CH4_selectivity": float(result.methane_selectivity[-1]),
        "temperature_global_min_K": float(np.min(temperature_field)),
        "temperature_global_max_K": float(np.max(temperature_field)),
        "axial_min_temperature_area_mean_K": float(np.min(temperature_area_mean)),
        "axial_max_temperature_area_mean_K": float(np.max(temperature_area_mean)),
        "axial_min_temperature_centerline_K": float(np.min(temperature_centerline)),
        "axial_max_temperature_centerline_K": float(np.max(temperature_centerline)),
        "axial_mean_temperature_area_mean_K": axial_mean_temperature_area,
        "axial_mean_temperature_centerline_K": axial_mean_temperature_centerline,
        "axial_min_CO2_conversion": float(np.min(conversion_area_mean)),
        "axial_max_CO2_conversion": float(np.max(conversion_area_mean)),
        "axial_mean_CO2_conversion": axial_mean_conversion,
    }


def summarize_1d_result(result, *, trapezoid_integral) -> dict[str, float | bool | str]:
    z_axis = np.asarray(result.z_m, dtype=float)
    temperature = np.asarray(result.temperature_K, dtype=float)
    conversion = np.asarray(result.conversion_CO2, dtype=float)
    length_effective = max(float(z_axis[-1] - z_axis[0]), 1.0e-30)

    return {
        "solver_success": result.solver_success,
        "solver_message": result.solver_message,
        "outlet_temperature_K": float(temperature[-1]),
        "outlet_pressure_bar": float(result.pressure_bar[-1]),
        "outlet_CO2_conversion": float(conversion[-1]),
        "temperature_min_K": float(np.min(temperature)),
        "temperature_max_K": float(np.max(temperature)),
        "axial_mean_temperature_K": float(trapezoid_integral(temperature, z_axis) / length_effective),
        "conversion_min": float(np.min(conversion)),
        "conversion_max": float(np.max(conversion)),
        "axial_mean_CO2_conversion": float(trapezoid_integral(conversion, z_axis) / length_effective),
    }


__all__ = [
    "full_1d_rows",
    "full_2d_axial_centerline_validation_rows",
    "full_2d_radial_validation_rows",
    "full_2d_rows",
    "fully_coupled_residual_rows",
    "radial_centers_from_edges",
    "save_fully_coupled_residual_convergence_plot",
    "summarize_1d_result",
    "summarize_2d_result",
    "taylor_outputs",
]
