"""Inspect native reactor_2d.npz and compare to sourced scalar Bremer anchor.
Usage: python scripts/inspect_results.py results/bremer2020_screen_64x8_100s/reactor_2d.npz
No digitization of published contours; this is NOT a full validation.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('npz',type=Path)
p.add_argument('--outdir',type=Path)
args=p.parse_args()
if not args.npz.exists(): raise SystemExit(f'File not found: {args.npz}')
z=np.load(args.npz,allow_pickle=False)
required=['time_s','z_m','r_edges_m','T_K','C_mol_m3','CO2_boundary_deficit','wall_heat_into_bed_W']
missing=[s for s in required if s not in z]
if missing: raise SystemExit('Missing fields: '+str(missing))
T=z['T_K'][-1]
radial_weights=np.diff(z['r_edges_m']**2)/(z['r_edges_m'][-1]**2)
mean_T=T@radial_weights
co2_conv= float(z['CO2_boundary_deficit'][-1])
wall_heat=float(z['wall_heat_into_bed_W'][-1])
# Definition in native solver: positive when heat enters the packed bed.
# At 550 K heating MAY produce positive heat flow, and heat removed by
# coolant = -wall_heat_into_bed_W. Use signed quantity faithfully.
Q_cool_removed=-wall_heat
if 'T_outlet_area_mean_K' in z:
    T_outlet=float(z['T_outlet_area_mean_K'][-1])
else:
    T_outlet=float(mean_T[-1])
metrics={
  'status':'native solver output inspection; screening surrogate closure, not verified Bremer reproduction',
  'end_time_s':float(z['time_s'][-1]),
  'Tmax_K':float(T.max()),
  'Tmax_area_mean_K':float(mean_T.max()),
  'T_outlet_area_mean_K':T_outlet,
  'CO2_conversion_based_on_boundary_deficit':co2_conv,
  'coolant_heat_removed_W_positive_for_outward_heat':Q_cool_removed,
  'paper_reference_coolant_heat_removed_W':1700.0,
  'relative_coolant_duty_deviation':float((Q_cool_removed-1700.0)/1700.0),
  'last_10s_max_T_change_K':float(np.max(np.abs(z['T_K'][-1]-z['T_K'][np.searchsorted(z['time_s'],max(0,float(z['time_s'][-1])-10))]))),
  'coolant_duty_sign_check': 'positive means cooling gas; negative means coolant heating gas'
}
outdir=args.outdir or args.npz.parent
outdir.mkdir(exist_ok=True,parents=True)
(outdir/'bremer_screen_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf8')
with (outdir/'bremer_screen_axial_profiles.csv').open('w',newline='',encoding='utf8') as fp:
    w=csv.writer(fp)
    w.writerow(['z_m','T_area_mean_K','T_axis_K','T_nearwall_K'])
    for j,zval in enumerate(z['z_m']): w.writerow([zval,mean_T[j],T[j,0],T[j,-1]])
try:
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(z['z_m'],mean_T,label='2D area mean')
    ax.plot(z['z_m'],T[:,0],label='2D axis',linestyle='--')
    ax.plot(z['z_m'],T[:,-1],label='2D near wall',linestyle=':')
    ax.set(xlabel='Axial position z (m)',ylabel='Temperature (K)',title='Bremer 2020 screen: native 2D solver (not validated)')
    ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(outdir/'bremer_screen_axial_temperature.png',dpi=170)
    plt.close(fig)
except ImportError: pass
print(json.dumps(metrics,ensure_ascii=False,indent=2))
