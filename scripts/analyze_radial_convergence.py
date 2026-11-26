#!/usr/bin/env python3
"""Postprocess radial refinement runs from the existing 2-D reactor solver.

Usage:
  uv run python scripts/analyze_radial_convergence.py \
    results/bremer_radial_Nr8_100s/reactor_2d.npz \
    results/bremer_radial_Nr12_100s/reactor_2d.npz \
    results/bremer_radial_Nr16_100s/reactor_2d.npz

Only compares same-z, same-time runs. 2-D area mean uses exact annular areas.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

def load_one(path):
    a = np.load(path, allow_pickle=False)
    required = ('T_K','time_s','z_m','r_m','r_edges_m','CO2_boundary_deficit','wall_heat_into_bed_W')
    missing = [k for k in required if k not in a.files]
    if missing:
        raise ValueError(f'{path}: missing arrays {missing}')
    T = a['T_K'][-1]           # (Nz,Nr)
    z = a['z_m']
    r = a['r_m']
    re = a['r_edges_m']
    w = np.diff(re ** 2) / re[-1]**2
    if abs(sum(w)-1) > 1e-10:
        raise ValueError('Invalid radial weights')
    m = T @ w
    zi,ri=np.unravel_index(T.argmax(),T.shape)
    t=a['time_s']
    ix=np.searchsorted(t,t[-1]-10)
    return dict(path=path, Nz=len(z), Nr=len(r), z=z, r=r, time=float(t[-1]),
                T=T, mean=m, peak=float(T.max()), peakz=float(z[zi]), peakr=float(r[ri]),
                mean_peak=float(m.max()), outlet_mean=float(m[-1]),
                radgap=float((T[:,0]-T[:,-1]).max()),
                X=float(a['CO2_boundary_deficit'][-1]),
                Q_W=float(-a['wall_heat_into_bed_W'][-1]),
                last10maxK=float(abs(a['T_max_K'][-1]-a['T_max_K'][ix])),
                Pinbar=float(a['inlet_pressure_bar'][-1]) if 'inlet_pressure_bar' in a.files else np.nan)

p=argparse.ArgumentParser()
p.add_argument('files', nargs='+', type=Path, help='reactor_2d.npz file(s)')
p.add_argument('--output',type=Path,default=Path('results/bremer_radial_analysis'))
args=p.parse_args()
rows=sorted([load_one(f) for f in args.files], key=lambda x:x['Nr'])
ref=rows[-1]
for x in rows:
    if x['Nz'] != ref['Nz'] or not np.allclose(x['z'],ref['z'],rtol=0,atol=1e-12):
        raise SystemExit('ERROR: axial grids not identical; hold Nz fixed')
    if abs(x['time']-ref['time']) > 1e-8:
        raise SystemExit('ERROR: end times not identical')
    x['Linf_mean_vs_finest_K']=float(np.max(np.abs(x['mean']-ref['mean'])))
    x['delta_Tmax_vs_finest_K']=abs(x['peak']-ref['peak'])
    x['delta_X_vs_finest_pp']=abs(x['X']-ref['X'])*100
    x['delta_Q_vs_finest_percent']=abs(x['Q_W']-ref['Q_W'])/max(abs(ref['Q_W']),1e-9)*100
    x['delta_Pinbar_vs_finest']=abs(x['Pinbar']-ref['Pinbar'])
args.output.mkdir(parents=True,exist_ok=True)
keys=['Nr','Nz','time','peak','mean_peak','outlet_mean','X','Q_W','Pinbar','peakz','peakr','radgap','last10maxK',
      'Linf_mean_vs_finest_K','delta_Tmax_vs_finest_K','delta_X_vs_finest_pp','delta_Q_vs_finest_percent','delta_Pinbar_vs_finest']
with (args.output/'radial_convergence.csv').open('w',encoding='utf-8',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=keys)
    wr.writeheader()
    for x in rows: wr.writerow({k:x[k] for k in keys})
for x in rows:
    print(f"Nr={x['Nr']:2} Tmax={x['peak']-273.15:8.3f} C  "
          f"Tmean,max={x['mean_peak']-273.15:8.3f} C "
          f"X={100*x['X']:7.3f}%  Qout={x['Q_W']:8.2f} W "
          f"diff mean vs Nr={ref['Nr']}: {x['Linf_mean_vs_finest_K']:.3f} K "
          f"diff Tmax: {x['delta_Tmax_vs_finest_K']:.3f} K")
try:
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8.5,5),layout='constrained')
    for x in rows: ax.plot(x['z'],x['mean']-273.15,label=f"Nr={x['Nr']}")
    ax.set(xlabel='z (m)', ylabel='Area-mean T (C)',title=f'Radial-grid convergence at t={ref["time"]:g} s')
    ax.legend();ax.grid(alpha=.3)
    fig.savefig(args.output/'area_mean_profiles.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,5),layout='constrained')
    for x in rows: ax.plot(x['z'],x['T'][:,0]-273.15,label=f"Nr={x['Nr']}")
    ax.set(xlabel='z (m)',ylabel='T at inner radial cell (C)',title='Near-axis cell: positions vary slightly with Nr')
    ax.legend();ax.grid(alpha=.3)
    fig.savefig(args.output/'near_axis_profiles.png',dpi=180);plt.close(fig)
except ImportError: print('matplotlib not installed; CSV saved, skipping plots')
print(f'Outputs: {args.output.resolve()}')
