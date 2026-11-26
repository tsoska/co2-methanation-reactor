import json,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
 manifest=json.loads((ROOT/'configs/comparison_1d_2d/manifest.json').read_text());rows=[]
 for c in manifest['cases']:
  arrays={}
  for dim in ['1d','2d']:
   cfg=json.loads((ROOT/c[dim]).read_text());f=ROOT/cfg['output']['directory']/(cfg['output']['basename']+'.npz')
   if not f.exists():continue
   a=np.load(f);T=a['T_K'];C=a['C_mol_m3'];times=a['time_s']
   if dim=='2d':
    w=np.diff(a['r_edges_m']**2);w/=w.sum();mean=T@w;spread=np.ptp(T[-1],axis=-1).max()
   else:mean=T;spread=0
   prior=np.argmin(abs(times-(times[-1]-10)))
   row={'case':c['name'],'dimension':dim,'time_s':float(times[-1]),'Tmax_C':float(T[-1].max()-273.15),'Tmean_max_C':float(mean[-1].max()-273.15),'Tout_area_C':float(mean[-1,-1]-273.15),'z_mean_hotspot_m':float(a['z_m'][mean[-1].argmax()]),'X_CO2_percent':float(100*a['CO2_boundary_deficit'][-1]),'Qwall_removed_W':float(-a['wall_heat_into_bed_W'][-1]),'max_radial_T_range_K':float(spread),'max_local_T_change_last_10s_K':float(abs(T[-1]-T[prior]).max()),'X_change_last_10s_pp':float(100*abs(a['CO2_boundary_deficit'][-1]-a['CO2_boundary_deficit'][prior]))}
   rows.append(row);arrays[dim]=(a,mean)
  if len(arrays)==2:
   a,A=arrays['1d'];b,B=arrays['2d']
   if not np.allclose(a['z_m'],b['z_m']) or not np.allclose(a['time_s'],b['time_s']):raise ValueError('Different grids or times; do not compare directly')
   import matplotlib.pyplot as plt
   fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].plot(a['z_m'],A[-1]-273.15,label='1D');ax[0].plot(b['z_m'],B[-1]-273.15,label='2D area mean');ax[0].plot(b['z_m'],b['T_K'][-1,:,0]-273.15,'--',label='2D axis cell');ax[0].set(xlabel='z (m)',ylabel='Temperature (C)');ax[0].legend()
   ax[1].plot(a['time_s'],100*a['CO2_boundary_deficit'],label='1D');ax[1].plot(b['time_s'],100*b['CO2_boundary_deficit'],label='2D');ax[1].set(xlabel='Time (s)',ylabel='CO2 conversion (%)');ax[1].legend();fig.tight_layout()
   out=ROOT/'results/comparison_1d_2d';out.mkdir(parents=True,exist_ok=True);fig.savefig(out/(c['name']+'_comparison.png'),dpi=170);plt.close(fig)
 if rows:
  out=ROOT/'results/comparison_1d_2d';out.mkdir(parents=True,exist_ok=True)
  with (out/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  print('Saved',out/'summary.csv')
 else:print('No completed results found.')
if __name__=='__main__':main()
