"""Compare saved 1D and 2D methanation NPZ temperature fields.

Usage:
  uv run python compare_profiles.py --one results/limit_1d/limit_1d.npz --two results/your_matched_2d/reactor_2d.npz --time 60

Converts 2D annular temperature field to the proper area-weighted mean.
The 2D outermost radial-cell temperature is not the exact wall temperature.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def dixon_u(h_w: float, lam_r: float, D: float) -> float:
    # Dixon (1996), doi:10.1016/0255-2701(96)80012-2.
    Bi = h_w*D/(2.0*lam_r)
    return 1.0/(1.0/h_w + D/(6.0*lam_r)*(Bi+3.0)/(Bi+4.0))


def at_time(t, f, target):
    """Linear interpolation in time for scalar, axial or radial 2D fields."""
    t = np.asarray(t, dtype=float)
    if target < t[0]-1e-8 or target > t[-1]+1e-8:
        raise ValueError(f"Requested {target}s outside [{t[0]}, {t[-1]}]s")
    j = int(np.searchsorted(t, target))
    if j == 0: return f[0]
    if j == len(t): return f[-1]
    if abs(t[j]-target)<1e-9: return f[j]
    alpha = (target-t[j-1])/(t[j]-t[j-1])
    return (1-alpha)*f[j-1]+alpha*f[j]


def run(one_path, two_path, time_s, output_dir):
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(one_path) as d1, np.load(two_path) as d2:
        z1=np.asarray(d1['z_m'],float); z2=np.asarray(d2['z_m'],float)
        T1=at_time(d1['time_s'],d1['T_K'],time_s)
        T2=at_time(d2['time_s'],d2['T_K'],time_s)
        edges=np.asarray(d2['r_edges_m'],float)
        weights=np.diff(edges**2)/(edges[-1]**2-edges[0]**2)
        if T2.ndim!=2 or T2.shape[1]!=len(weights):
            raise ValueError('Unexpected 2D array shape or radial grid data')
        if not np.isclose(weights.sum(),1.0,rtol=0,atol=1e-9):
            raise ValueError('Area weights do not sum to one')
        Tmean=T2@weights
        T1on2=np.interp(z2,z1,T1)
        delta=Tmean-T1on2
        def conversion(d):
            if 'CO2_boundary_deficit' not in d.files: return None
            return float(at_time(d['time_s'],d['CO2_boundary_deficit'],time_s))
        summary={
            'note':'Comparison of recorded reactor outputs; no new solver run',
            'time_s':time_s, 'one_npz':str(one_path), 'two_npz':str(two_path),
            'Nz_1D':len(z1),'Nz_2D':len(z2),'Nr_2D':T2.shape[1],
            'Tmax_1D_C':float(T1.max()-273.15),
            'Tmax_2D_local_C':float(T2.max()-273.15),
            'Tmax_2D_area_mean_C':float(Tmean.max()-273.15),
            'max_abs_mean_temperature_difference_K':float(abs(delta).max()),
            'mean_temperature_difference_at_1D_hotspot_K':float(np.interp(z1[np.argmax(T1)],z2,Tmean)-T1.max()),
            'outlet_1D_C':float(T1[-1]-273.15),
            'outlet_2D_area_mean_C':float(Tmean[-1]-273.15),
            'outlet_mean_difference_K':float(Tmean[-1]-T1[-1]),
            'CO2_boundary_deficit_1D':conversion(d1),
            'CO2_boundary_deficit_2D':conversion(d2),
            'max_radial_temperature_spread_K':float(np.max(T2.max(axis=1)-T2.min(axis=1))),
        }
        with (output_dir/'comparison_summary.json').open('w', encoding='utf8') as f:
            json.dump(summary,f,ensure_ascii=False,indent=2)
        with (output_dir/'axial_temperature_profiles.csv').open('w', newline='', encoding='utf8') as f:
            w=csv.writer(f);w.writerow(['z_m','T_1D_C','T_2D_area_mean_C','T_2D_axis_cell_C','T_2D_outermost_cell_C','mean_delta_K'])
            for zz,t1,tm,tc,tw,dd in zip(z2,T1on2,Tmean,T2[:,0],T2[:,-1],delta):
                w.writerow([zz,t1-273.15,tm-273.15,tc-273.15,tw-273.15,dd])
        fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
        ax.plot(z1,T1-273.15,label='1D temperature',linewidth=2)
        ax.plot(z2,Tmean-273.15,label='2D area mean',linewidth=2)
        ax.plot(z2,T2[:,0]-273.15,label='2D axis cell',linestyle='--')
        ax.plot(z2,T2[:,-1]-273.15,label='2D outermost radial cell',linestyle=':')
        ax.set(xlabel='Axial position z (m)',ylabel='Temperature (°C)',title=f'Actual reactor NPZ output | t={time_s:g} s')
        ax.grid(alpha=.2);ax.legend()
        fig.savefig(output_dir/'axial_temperature_comparison.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
        ax.plot(z2,delta)
        ax.axhline(0,linewidth=1,linestyle='--')
        ax.set(xlabel='Axial position z (m)',ylabel='T_2D mean - T_1D (K)',title=f'Area-mean temperature discrepancy | t={time_s:g} s')
        ax.grid(alpha=.2)
        fig.savefig(output_dir/'area_mean_difference.png',dpi=180);plt.close(fig)
        print(json.dumps(summary,ensure_ascii=False,indent=2))
        return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--one',required=True,help='1D NPZ (T_K of shape time,z)')
    p.add_argument('--two',required=True,help='2D NPZ (T_K of shape time,z,r)')
    p.add_argument('--time',type=float,default=60.0)
    p.add_argument('--out',default='results/1d_2d_dixon_comparison')
    args=p.parse_args()
    run(args.one,args.two,args.time,args.out)
