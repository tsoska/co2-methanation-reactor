from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")


def save_condition_number_profiles(diagnostics, output_png: Path):
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)
    layers = np.asarray([item.layer_index for item in diagnostics], dtype=float)
    species_cond = np.asarray([item.species_matrix_condition for item in diagnostics], dtype=float)
    temperature_cond = np.asarray([item.temperature_matrix_condition for item in diagnostics], dtype=float)

    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    axis.semilogy(layers, species_cond, label="Species matrix")
    axis.semilogy(layers, temperature_cond, label="Temperature matrix")
    axis.set_xlabel("Axial layer")
    axis.set_ylabel("Condition number [-]")
    axis.grid(alpha=0.3)
    axis.legend()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


__all__ = ["save_condition_number_profiles"]
