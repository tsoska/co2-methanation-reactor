from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

folder = Path("results/current_axial")
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
labels = {"both":"Full model", "heat":"Heat only", "zero":"Both off",
          "mass_only":"Mass only", "base":"Static conduction",
          "mass":"Mass + static conduction"}
with np.load(folder/"both_128.npz") as full:
    reference = full["T_K"]
for name, label in labels.items():
    with np.load(folder/f"{name}_128.npz") as data:
        T = data["T_K"]
        t = data["time_s"]
        z = data["z_m"]
        axes[0,0].plot(z, T[-1]-273.15, label=label)
        axes[0,1].plot(z, T[-1]-reference[-1])
        axes[1,0].plot(t, T.max(axis=1)-273.15)
        axes[1,1].plot(t, data["conversion"]*100)
for ax, (x,y) in zip(axes.flat, [
        ("Axial position (m)", "Temperature at 300 s (°C)"),
        ("Axial position (m)", "Difference from full model at 300 s (K)"),
        ("Time (s)", "Maximum bed temperature (°C)"),
        ("Time (s)", "Outlet CO₂ conversion (%)")]):
    ax.set(xlabel=x, ylabel=y)
    ax.grid(alpha=.25)
axes[0,0].legend(fontsize=8)
fig.savefig(folder/"comparison.png", dpi=160)
