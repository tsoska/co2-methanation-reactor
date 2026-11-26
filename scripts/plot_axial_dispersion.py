"""Summarise the saved 1D cases and write the profile comparison."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

folder = Path('results/axial_dispersion')
fig, (ax, bx) = plt.subplots(1,2,figsize=(10,4),layout='constrained')
rows = []
for path in sorted(folder.glob('*_*.npz')):
    case,nz = path.stem.rsplit('_',1)
    with np.load(path) as data:
        temp = data['T_K'][-1]-273.15
        peak = temp.argmax()
        conversion = data['conversion'][-1]
        rows.append([case,nz,float(data['D_ax']),float(data['k_ax']),temp[peak],
                     data['z_m'][peak],temp[-1],conversion,max(abs(temp-(data['T_K'][-2]-273.15)))])
        if nz == '128':
            label = {'base':'Static conduction','zero':'No axial transport except advection',
                     'mass':'Static conduction + mass dispersion','heat':'Static conduction + heat dispersion',
                     'both':'Static conduction + both'}[case]
            ax.plot(data['z_m'],temp,label=label)
            bx.plot(data['time_s'],data['T_K'].max(axis=1)-273.15,label=label)
ax.set(xlabel='Axial position (m)',ylabel='Temperature at 300 s (°C)')
bx.set(xlabel='Time (s)',ylabel='Maximum temperature (°C)')
bx.set_xlim(0,300)
ax.legend(fontsize=7)
for panel in (ax,bx): panel.grid(alpha=.25)
fig.savefig(folder/'comparison.png',dpi=170)
with (folder/'summary.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['case','Nz','D_ax_m2_s','k_ax_W_m_K','Tmax_C','z_peak_m','T_out_C','X_CO2','final_profile_change_last_3p75s_K'])
    writer.writerows(rows)
