"""Axial finite-volume grid refinement at independently settled steady states."""
from pathlib import Path
import argparse
import copy
import csv
import json
import time
import numpy as np
from .ignition_scan import Scan, save_json, digest, validate
from .pseudohomogeneous_1d import read_config, build


def settings(spec):
    expected={'Nz_values','physical','solver','settling'}
    if set(spec)!=expected:
        raise ValueError('Study requires Nz_values, physical, solver and settling')
    ns=spec['Nz_values']
    if not isinstance(ns,list) or len(ns)<3 or any(type(n) is not int or n<2 for n in ns) or ns!=sorted(set(ns)):
        raise ValueError('Use at least three distinct increasing integer Nz values >=2')
    physical=spec['physical']
    if set(physical)!={'length_m','diameter_m','molar_flow_mol_s','pressure_bar','feed_temperature_K','coolant_K'}:
        raise ValueError('Unexpected/missing physical settings')
    if set(spec['solver'])!={'rtol','atol','max_step_s'}:
        raise ValueError('Solver requires rtol, atol, max_step_s')
    for key,v in {**physical,**spec['solver']}.items():
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or v<=0:
            raise ValueError('Invalid '+key)
    s=dict(spec['settling'])
    s.update(coolant_min_K=400.,coolant_max_K=440.,initial_step_K=4.,min_step_K=.5,
             refine_delta_T_K=30.,refine_delta_X=.05,branch_difference_K=1.,max_cases=1)
    validate(s)
    return s


def case_config(base,spec,nz):
    cfg=copy.deepcopy(base);p=spec['physical']
    cfg['reactor'].update(Nz=nz,length_m=p['length_m'],diameter_m=p['diameter_m'])
    cfg['feed'].update(pressure_bar=p['pressure_bar'],temperature_K=p['feed_temperature_K'],
        total_molar_flow_mol_s=p['molar_flow_mol_s'],
        mole_fractions={'CO2':.2,'H2':.8,'CH4':0.,'H2O':0.,'N2':0.})
    cfg['thermal']['initial_solid_temperature_K']=p['feed_temperature_K']
    cfg.pop('initial_mole_fractions',None)
    cfg['cooling']['temperature_K']=p['coolant_K']
    cfg['time'].update(spec['solver'])
    return cfg


def projection(nc,nf):
    # Piecewise-constant FV overlap projection: fine cell averages -> coarse cells.
    a=np.linspace(0,1,nc+1);b=np.linspace(0,1,nf+1)
    return np.maximum(0,np.minimum(a[1:,None],b[None,1:])-np.maximum(a[:-1,None],b[None,:-1]))*nc


def compare(a,pa,b,pb):
    result=dict(Nz_coarse=a['Nz'],Nz_fine=b['Nz'],both_settled=a['settled'] and b['settled'])
    keys=['delta_Tmax_K','delta_Tout_cell_K','delta_conversion_percentage_points',
          'T_profile_Linf_K','T_profile_RMS_K','C_profile_Linf_mol_m3','delta_hotspot_position_m']
    if not result['both_settled']:
        result.update({k:None for k in keys});return result
    w=projection(a['Nz'],b['Nz']);dt=pa['T_K']-w@pb['T_K'];dc=pa['C_mol_m3']-pb['C_mol_m3']@w.T
    result.update(delta_Tmax_K=abs(a['Tmax_C']-b['Tmax_C']),
        delta_Tout_cell_K=abs(a['Tout_C']-b['Tout_C']),
        delta_conversion_percentage_points=100*abs(a['conversion']-b['conversion']),
        T_profile_Linf_K=float(np.max(abs(dt))),T_profile_RMS_K=float(np.sqrt(np.mean(dt**2))),
        C_profile_Linf_mol_m3=float(np.max(abs(dc))),
        delta_hotspot_position_m=abs(a['hotspot_position_m']-b['hotspot_position_m']))
    return result


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def report(root,rows,profiles,spec):
    adjacent=[compare(rows[i-1],profiles[i-1],rows[i],profiles[i]) for i in range(1,len(rows))]
    finest=[compare(r,p,rows[-1],profiles[-1]) for r,p in zip(rows[:-1],profiles[:-1])]
    note=('Steady states tested independently. Differences are against another numerical grid, not exact errors. '
          'The finest available grid is provisional until all requested grids complete. '
          'Temperature/concentration profiles use conservative FV overlap projection. '
          'Tout is the last-cell temperature, whose coordinate changes with Nz. '
          'No automatic declaration of grid independence, Richardson order or GCI. '
          'Time integration tolerance and steady-state checks are separate from spatial convergence.')
    save_json(root/'grid_summary.json',dict(settings=spec,cases=rows,adjacent_comparisons=adjacent,
        comparisons_to_finest_available=finest,finest_available_Nz=rows[-1]['Nz'],
        complete=len(rows)==len(spec['Nz_values']),note=note))
    write_csv(root/'grid_summary.csv',rows);write_csv(root/'grid_adjacent.csv',adjacent);write_csv(root/'grid_vs_finest.csv',finest)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,key,label in zip(axs,['Tmax_C','Tout_C','conversion'],['Final maximum temperature (°C)','Final outlet cell temperature (°C)','Final CO2 conversion']):
        ax.plot([r['Nz'] for r in rows],[r[key] if r['settled'] else np.nan for r in rows],'o-')
        bad=[r for r in rows if not r['settled']]
        if bad:
            ax.scatter([r['Nz'] for r in bad],[r[key] for r in bad],color='red',marker='x',label='Not settled');ax.legend()
        ax.set(xlabel='Axial cells Nz',ylabel=label);ax.grid(alpha=.25);ax.ticklabel_format(useOffset=False)
    fig.savefig(root/'grid_metrics.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for r,p in zip(rows,profiles):
        label=f'Nz={r["Nz"]}'+(' (not settled)' if not r['settled'] else '')
        axs[0].plot(p['z_m'],p['T_K']-273.15,label=label)
        if r['settled'] and rows[-1]['settled'] and r['Nz']!=rows[-1]['Nz']:
            delta=p['T_K']-projection(r['Nz'],rows[-1]['Nz'])@profiles[-1]['T_K']
            axs[1].plot(p['z_m'],delta,label=label)
    axs[0].set(xlabel='z (m)',ylabel='Final temperature (°C)')
    axs[1].set(xlabel='z (m)',ylabel=f'T minus projected Nz={rows[-1]["Nz"]} (K)')
    for ax in axs:
        ax.grid(alpha=.25);ax.ticklabel_format(useOffset=False)
        if ax.lines:ax.legend()
    fig.savefig(root/'grid_profiles.png',dpi=180);plt.close(fig)


def execute(config,spec,output):
    s=settings(spec);base=read_config(config)
    if base['boundary']['inlet_flow_mode']!='fixed_molar_flow' or base['boundary'].get('outlet_pressure_bar') is not None:
        raise ValueError('Use fixed_molar_flow and outlet_pressure_bar=null')
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    signature=digest(dict(base=base,settings=spec));manifest=root/'grid_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['signature']!=signature:
        raise ValueError('Settings changed: use a new --output-dir')
    configs=[]
    for nz in spec['Nz_values']:
        cfg=case_config(base,spec,nz);_,_,op=build(cfg);configs.append((cfg,float(op.flow.pout/1e5)))
    save_json(manifest,dict(signature=signature,base=base,settings=spec))
    rows=[];profiles=[]
    for cfg,pout in configs:
        nz=cfg['reactor']['Nz'];folder=root/f'Nz_{nz}';scan=Scan(cfg,s,folder)
        save_json(folder/'effective_config.json',cfg)
        print(f'Grid {len(rows)+1}/{len(configs)}: Nz={nz}, dz={cfg["reactor"]["length_m"]/nz:g} m',flush=True)
        start=time.perf_counter();r=scan.case(spec['physical']['coolant_K'],None,f'Nz={nz}')
        with np.load(r['restart'],allow_pickle=False) as d:
            p=dict(z_m=d['z_m'].copy(),T_K=d['T_K'][-1].copy(),C_mol_m3=d['C_mol_m3'][-1].copy())
            pin=float(d['inlet_pressure_bar'][-1])
        r.update(Nz=nz,dz_m=cfg['reactor']['length_m']/nz,hotspot_position_m=float(p['z_m'][np.argmax(p['T_K'])]),
            final_inlet_pressure_bar=pin,outlet_pressure_bar=pout)
        timing=folder/'timing.json'
        # Preserve initial runtime when loading cached results; includes completed work in this invocation only.
        if not timing.exists():save_json(timing,dict(invocation_wall_seconds=time.perf_counter()-start))
        r.update(json.loads(timing.read_text()))
        np.savez_compressed(folder/'final_profile.npz',**p)
        rows.append(r);profiles.append(p);report(root,rows,profiles,spec)
        if not r['settled']:
            raise RuntimeError('Grid did not settle: partial report saved. Increase max_time_s in a new output directory.')
    print(f'Complete: {root}/grid_adjacent.csv and grid_profiles.png',flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/koschany_1d_fast.json')
    p.add_argument('--study',default='configs/steady_grid_convergence.json')
    p.add_argument('--output-dir',default='results/grid_Tc430')
    a=p.parse_args();execute(a.config,json.loads(Path(a.study).read_text()),a.output_dir)

if __name__=='__main__':main()
