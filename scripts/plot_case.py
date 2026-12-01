from pathlib import Path
import numpy as np
import csv
import sys
import matplotlib.pyplot as plt
p=Path(sys.argv[1]);tc=float(sys.argv[2])
fig,ax=plt.subplots(2,2,figsize=(9,6),layout='constrained')
rows=[]
for case,label in [('no_film','Without film'),('film','With film')]:
    a=np.load(p/(case+'.npz'));ts=a['time_s'];z=a['z_m'];temp=a['T_C'];r=a['rate_mol_m3bed_s'];x=a['X_pct']
    top=temp.max(axis=1)
    row={'case':case,'coolant_K':tc,'Tmax_C':top[-1],'hotspot_m':z[temp[-1].argmax()],'peak_rate_mol_m3bed_s':r[-1].max(),'conversion_pct':x[-1],'max_dT_last10s_K':abs(temp[-1]-temp[-11]).max()}
    for threshold in [320,350,400,450,500]:
        hit=np.where(top>=threshold)[0]
        row[f't_{threshold}C_s']=None if not len(hit) else np.interp(threshold,top[hit[0]-1:hit[0]+1],ts[hit[0]-1:hit[0]+1])
    rows.append(row)
    for panel,xx,yy,xlab,ylab in [(ax[0,0],ts,top,'Time (s)','Maximum bed temperature (°C)'),(ax[0,1],z,temp[-1],'Axial distance (m)','Final temperature (°C)'),(ax[1,0],ts,x,'Time (s)','Outlet CO₂ conversion (%)'),(ax[1,1],z,r[-1],'Axial distance (m)','Final rate (mol CO₂ / m³ bed / s)')]:
        panel.plot(xx,yy,label=label);panel.set(xlabel=xlab,ylabel=ylab);panel.legend()
fig.suptitle(f'CO₂ methanation at coolant temperature {tc:g} K')
fig.savefig(p/'comparison.png',dpi=170)
with (p/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(rows)
