from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")


def _mesh(z_m, r_m, field_shape=None, radial_scale_factor=1.0):
    """Create mesh grid with optional radial stretching for visibility.
    
    Args:
        z_m: axial coordinates
        r_m: radial coordinates/edges
        field_shape: shape of field data to infer cell centers vs edges
        radial_scale_factor: multiplier for radial dimension (>1 stretches r-axis for visibility)
    
    Returns:
        (z_grid, r_grid) for use in pcolormesh, with r scaled by radial_scale_factor
    """
    z_coords = np.asarray(z_m)
    r_edges = np.asarray(r_m)
    if field_shape is not None and len(r_edges) == field_shape[1] + 1:
        r_coords = 0.5 * (r_edges[:-1] + r_edges[1:])
    else:
        r_coords = r_edges
    r_coords = r_coords * float(radial_scale_factor)
    return np.meshgrid(z_coords, r_coords, indexing="ij")


def save_full_2d_methanation_fields(result, output_png: Path, radial_scale_factor=3.0):
    """Save 2D field contour plots.
    
    Args:
        result: 2D methanation result object
        output_png: path to save the plot
        radial_scale_factor: multiplier for radial axis (default 3.0 for visibility)
                           set to 1.0 for true aspect ratio
    """
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)
    z_grid, r_grid = _mesh(result.z_m, result.r_m, field_shape=np.asarray(result.temperature_K).shape, radial_scale_factor=radial_scale_factor)
    fields = [
        (np.asarray(result.temperature_K), "Temperature [K]", "inferno"),
        (np.asarray(result.mole_fraction["CO2"]), "CO2 mole fraction [-]", "viridis"),
        (np.asarray(result.mole_fraction["H2"]), "H2 mole fraction [-]", "cividis"),
        (np.asarray(result.mole_fraction["CH4"]), "CH4 mole fraction [-]", "magma"),
        (np.asarray(result.local_conversion_CO2), "Local CO2 conversion [-]", "plasma"),
        (np.asarray(result.reaction_rate_mol_m3_s), "Rate [mol/m³/s]", "turbo"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
    for axis, (data, label, cmap) in zip(axes.reshape(-1), fields):
        finite_data = np.asarray(data, dtype=float)
        finite_mask = np.isfinite(finite_data)
        if not np.any(finite_mask):
            axis.text(0.5, 0.5, "No finite data", ha="center", va="center", transform=axis.transAxes)
            axis.set_xlabel("Axial position z [m]")
            axis.set_ylabel("Radial position (scaled)" + (f" [×{radial_scale_factor}]" if radial_scale_factor != 1.0 else " [-]"))
            axis.set_title(label)
            continue
        valid_values = finite_data[finite_mask]
        vmin = float(np.percentile(valid_values, 1.0))
        vmax = float(np.percentile(valid_values, 99.0))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-12:
            center = float(np.mean(valid_values))
            spread = max(float(np.std(valid_values)), 1e-9, abs(center) * 1e-6)
            vmin = center - spread
            vmax = center + spread
        plot = axis.pcolormesh(z_grid, r_grid, finite_data, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_xlabel("Axial position z [m]")
        axis.set_ylabel("Radial position (scaled)" + (f" [×{radial_scale_factor}]" if radial_scale_factor != 1.0 else " [-]"))
        axis.set_title(label)
        axis.set_aspect("auto")
        fig.colorbar(plot, ax=axis, label=label)
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def save_full_2d_methanation_axial_profiles(cinf_result, hard_result, output_png: Path):
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)
    z = np.asarray(cinf_result.z_m)
    profiles = [
        (np.asarray(cinf_result.area_mean_temperature_K), np.asarray(hard_result.area_mean_temperature_K), "Area-mean temperature [K]"),
        (np.asarray(cinf_result.conversion_CO2), np.asarray(hard_result.conversion_CO2), "CO2 conversion [-]"),
        (np.asarray(cinf_result.pressure_bar), np.asarray(hard_result.pressure_bar), "Pressure [bar]"),
        (np.asarray(cinf_result.area_mean_mole_fraction["CH4"]), np.asarray(hard_result.area_mean_mole_fraction["CH4"]), "Area-mean x_CH4 [-]"),
        (np.asarray(cinf_result.area_mean_mole_fraction["CO2"]), np.asarray(hard_result.area_mean_mole_fraction["CO2"]), "Area-mean x_CO2 [-]"),
        (np.asarray(cinf_result.area_mean_mole_fraction["H2"]), np.asarray(hard_result.area_mean_mole_fraction["H2"]), "Area-mean x_H2 [-]"),
        (np.asarray(cinf_result.area_mean_mole_fraction["H2O"]), np.asarray(hard_result.area_mean_mole_fraction["H2O"]), "Area-mean x_H2O [-]"),
        (np.asarray(cinf_result.total_molar_flow_mol_s), np.asarray(hard_result.total_molar_flow_mol_s), "Total molar flow [mol/s]"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8), constrained_layout=True)
    for axis, (cinf_values, hard_values, ylabel) in zip(axes.reshape(-1), profiles):
        axis.plot(z, cinf_values, label="C∞ algorithmic guards", linewidth=2.2)
        axis.plot(z, hard_values, label="Hard guards", linewidth=2.0, linestyle="--")
        axis.set_xlabel("Axial position z [m]")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
        axis.legend()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


__all__ = ["save_full_2d_methanation_fields", "save_full_2d_methanation_axial_profiles"]
