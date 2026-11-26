"""Independent molar-flow startup cases using the existing transient solver."""
from pathlib import Path
import copy
import csv
import json
import numpy as np
from .ignition_scan import Scan, save_json, digest, validate
from .pseudohomogeneous_1d import read_config, build


def settings(spec):
    allowed={'flow_factors','baseline_mol_s','pressure_bar','coolant_K','chunk_s','window_s','min_time_s','max_time_s',
             'T_tolerance_K','C_atol_mol_m3','C_rtol','consecutive_windows'}
    if set(spec)!=allowed: raise ValueError('Unexpected/missing flow study settings')
    ps=spec['flow_factors']
    if not isinstance(ps,list) or not ps or any(isinstance(p,bool) or not isinstance(p,(int,float)) or not np.isfinite(p) or p<=0 for p in ps) or len(set(ps))!=len(ps):
        raise ValueError('Use distinct positive flow factors')
    if not isinstance(spec['coolant_K'],(int,float)) or not np.isfinite(spec['coolant_K']) or spec['coolant_K']<=0:
        raise ValueError('Invalid coolant temperature')
    for key in ('baseline_mol_s','pressure_bar'):
        if isinstance(spec[key],bool) or not isinstance(spec[key],(int,float)) or not np.isfinite(spec[key]) or spec[key]<=0:
            raise ValueError('Invalid '+key)
    # Reuse only the chunk integration/checkpoint engine, never continuation.
    s={k:v for k,v in spec.items() if k not in ('flow_factors','baseline_mol_s','pressure_bar','coolant_K')}
    s.update(coolant_min_K=400.,coolant_max_K=440.,initial_step_K=4.,min_step_K=.5,
             refine_delta_T_K=30.,refine_delta_X=.05,branch_difference_K=1.,max_cases=1)
    validate(s)
    return s


def collect(row):
    last=Path(row['restart']); chunks=sorted(last.parent.parent.glob('chunk_*/complete.json'))
    histories={k:[] for k in ('time_s','T_max_K','T_outlet_cell_K','CO2_boundary_deficit','inlet_pressure_bar')}
    elapsed=0.
    for marker in chunks:
        with np.load(marker.parent/'reactor_1d.npz',allow_pickle=False) as d:
            start=0 if not histories['time_s'] else 1
            for k in histories:
                v=d[k][start:]+elapsed if k=='time_s' else d[k][start:]
                histories[k].extend(v.tolist())
            elapsed+=float(d['time_s'][-1])
    with np.load(last,allow_pickle=False) as d:
        profiles={k:d[k].copy() for k in ('z_m','T_K','C_mol_m3','eta')}
    h={k:np.array(v) for k,v in histories.items()}
    row['peak_Tmax_C']=float(h['T_max_K'].max()-273.15)
    row['final_inlet_pressure_bar']=float(h['inlet_pressure_bar'][-1])
    row['settling_check_time_s']=row['simulated_time_s'] if row['settled'] else None
    return h,profiles


def report(root,rows,traces,spec):
    save_json(root/'summary.json',{'settings':spec,'cases':rows,
        'note':'Independent startups. Flow axis is total feed mol/s. Nominal pressure is held fixed; fixed-flow Ergun solves actual inlet pressure. Unsettled endpoints are not steady states. No automatic ignition classification.'})
    with (root/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,key,label in zip(axs,['Tmax_C','conversion','settling_check_time_s'],['Final maximum temperature (°C)','Final CO2 conversion','Settling check time (s)']):
        settled=sorted((r for r in rows if r['settled']),key=lambda r:r['molar_flow_mol_s'])
        ax.plot([r['molar_flow_mol_s'] for r in settled],[r[key] for r in settled],'o-')
        if key!='settling_check_time_s':
            bad=[r for r in rows if not r['settled']]
            if bad:ax.scatter([r['molar_flow_mol_s'] for r in bad],[r[key] for r in bad],marker='x',color='red',label='Not settled');ax.legend()
        ax.set(xlabel='Total molar flow (mol/s)',ylabel=label);ax.grid(alpha=.25);ax.ticklabel_format(useOffset=False)
    fig.savefig(root/'flow_scan.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for row,(h,p) in zip(rows,traces):
        label=f'{row["molar_flow_mol_s"]:g} mol/s'+(' (not settled)' if not row['settled'] else '')
        axs[0,0].plot(h['time_s'],h['T_max_K']-273.15,label=label)
        axs[0,1].plot(h['time_s'],h['CO2_boundary_deficit'],label=label)
        axs[1,0].plot(p['z_m'],p['T_K'][-1]-273.15,label=label)
        axs[1,1].plot(h['time_s'],h['T_outlet_cell_K']-273.15,label=label)
    labels=[('Time (s)','Maximum temperature (°C)'),('Time (s)','CO2 boundary deficit (includes storage)'),('z (m)','Final temperature (°C)'),('Time (s)','Outlet cell temperature (°C)')]
    for ax,(x,y) in zip(axs.flat,labels):ax.set(xlabel=x,ylabel=y);ax.grid(alpha=.25);ax.legend();ax.ticklabel_format(useOffset=False)
    fig.savefig(root/'flow_profiles.png',dpi=150);plt.close(fig)


def execute(config,spec,output):
    s=settings(spec);base=read_config(config)
    if base['boundary'].get('outlet_pressure_bar') is not None:
        raise ValueError('Flow cases require boundary.outlet_pressure_bar=null for a matching Ergun outlet estimate at each flow')
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    signature=digest({'base':base,'settings':spec})
    manifest=root/'flow_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['signature']!=signature:
        raise ValueError('Settings changed: use a different --output-dir')
    # Validate all cases before launching the first simulation.
    configs=[]
    for factor in spec['flow_factors']:
        cfg=copy.deepcopy(base)
        cfg['feed']['total_molar_flow_mol_s']=spec['baseline_mol_s']*factor
        cfg['feed']['pressure_bar']=spec['pressure_bar']
        cfg['cooling']['temperature_K']=spec['coolant_K']
        _,_,op=build(cfg)
        configs.append((cfg,float(op.flow.pout/1e5)))
    save_json(manifest,{'signature':signature,'base':base,'settings':spec})
    rows=[];traces=[]
    for i,(cfg,pout) in enumerate(configs):
        flow=cfg['feed']['total_molar_flow_mol_s']
        print(f'Independent startup {i+1}/{len(configs)}: F={flow:g} mol/s, coolant={spec["coolant_K"]:g} K',flush=True)
        scan=Scan(cfg,s,root/f'case_{i:02d}')
        row=scan.case(spec['coolant_K'],None,f'F={flow:g} mol/s')
        row.update(molar_flow_mol_s=flow,flow_factor=spec['flow_factors'][i],nominal_pressure_bar=spec['pressure_bar'],outlet_pressure_bar=pout)
        trace=collect(row);rows.append(row);traces.append(trace)
        h,p=trace
        np.savez_compressed(root/f'case_{i:02d}'/'startup_history.npz',**h)
        report(root,rows,traces,spec)
        if not row['settled']: print('Not settled at maximum duration; recorded, proceeding to next independent case.',flush=True)
    print(f'Completed {len(rows)} cases. Results: {root}',flush=True)
    return rows


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/koschany_1d_fast.json')
    p.add_argument('--study',default='configs/flow_cases.json')
    p.add_argument('--output-dir',default='results/flow_cases_Nz64')
    a=p.parse_args();execute(a.config,json.loads(Path(a.study).read_text()),a.output_dir)

if __name__=='__main__':main()
