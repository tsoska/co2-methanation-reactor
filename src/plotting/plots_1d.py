from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")


def save_methanation_1d_summary(steady1d_result, output_png: Path):
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)
    z_ode = np.asarray(steady1d_result.z_m)
    profiles = [
        (np.asarray(steady1d_result.temperature_K), "Methanation Temperature [K]"),
        (np.asarray(steady1d_result.conversion_CO2), "Methanation CO2 Conversion [-]"),
        (np.asarray(steady1d_result.pressure_bar), "Methanation Pressure [bar]"),
        (np.asarray(steady1d_result.mole_fractions["CO2"]), "Methanation x_CO2 [-]"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for axis, (ode_values, ylabel) in zip(axes.reshape(-1), profiles):
        axis.plot(z_ode, ode_values, label="Thermochemical stiff 1D ODE", linewidth=2.0, linestyle="--")
        axis.set_xlabel("Axial position z [m]")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
        axis.legend()

    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def save_steady_1d_species_profiles(steady1d_result, output_png: Path):
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)
    z = np.asarray(steady1d_result.z_m)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for name, values in steady1d_result.mole_fractions.items():
        axes[0, 0].plot(z, values, label=name, linewidth=2)
    axes[0, 0].set_ylabel("Mole fraction [-]")
    axes[0, 0].set_xlabel("z [m]")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(z, steady1d_result.temperature_K, color="tab:red", linewidth=2.2)
    axes[0, 1].set_ylabel("Temperature [K]")
    axes[0, 1].set_xlabel("z [m]")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(z, steady1d_result.conversion_CO2, label="CO2 conversion", linewidth=2.2)
    axes[1, 0].plot(z, steady1d_result.methane_selectivity, label="CH4 selectivity", linewidth=2.0, linestyle="--")
    axes[1, 0].set_ylabel("Efficiency [-]")
    axes[1, 0].set_xlabel("z [m]")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(z, steady1d_result.reaction_rate_mol_per_m3_s, label="Reaction rate", linewidth=2.0)
    axes[1, 1].set_ylabel("Rate [mol/m³/s]")
    axes[1, 1].set_xlabel("z [m]")
    axes[1, 1].grid(alpha=0.3)

    fig.savefig(output_png, dpi=180)
    plt.close(fig)


__all__ = ["save_methanation_1d_summary", "save_steady_1d_species_profiles"]
