"""Run in the results folder, with both NPZ files present."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1] / 'results' / 'comparison_430K'
pseudo = np.load(root/'reactor_1d.npz')
hetero = np.load(root/'heterogeneous_430K.npz')
fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
for label, data, field in [('Pseudo-homogeneous',pseudo,'T_K'),
                           ('Wakao gas',hetero,'T_g_K'),
                           ('Wakao solid',hetero,'T_s_K')]:
    temp = data[field] - 273.15
    axes[0,0].plot(data['z_m'],temp[-1],label=label)
    axes[0,1].plot(data['time_s'],temp.max(axis=1),label=label)
axes[0,0].set(xlabel='Axial position (m)',ylabel='Temperature at 300 s (°C)')
axes[0,1].set(xlabel='Time (s)',ylabel='Peak temperature (°C)')
axes[0,0].legend()
axes[1,0].plot(pseudo['time_s'],100*pseudo['CO2_boundary_deficit'],label='Pseudo-homogeneous')
axes[1,0].plot(hetero['time_s'],100*hetero['conversion'],label='Heterogeneous')
axes[1,0].legend()
axes[1,0].set(xlabel='Time (s)',ylabel='Inlet–outlet CO₂ deficit (%)')
axes[1,1].plot(hetero['z_m'],hetero['T_s_K'][-1]-hetero['T_g_K'][-1])
axes[1,1].axhline(0,color='gray',lw=.8)
axes[1,1].set(xlabel='Axial position (m)',ylabel='Solid − gas at 300 s (K)')
for ax in axes.flat: ax.grid(alpha=.25)
fig.savefig(root/'comparison.png',dpi=180)
with (root/'final_profiles.csv').open('w',newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['z_m','pseudo_C','hetero_gas_C','hetero_solid_C'])
    writer.writerows(zip(pseudo['z_m'],pseudo['T_K'][-1]-273.15,
                         hetero['T_g_K'][-1]-273.15,hetero['T_s_K'][-1]-273.15))
