"""Independent initial bed compositions, with identical continuing feed."""
from pathlib import Path
import copy,json,csv
import numpy as np
from .pseudohomogeneous_1d import read_config,build,validate_initial_composition
from .ignition_scan import Scan,save_json,digest
from .flow_cases import settings as flow_settings, collect


def prepare(config,spec):
    expected={'cases','molar_flow_mol_s','pressure_bar','coolant_K','chunk_s','window_s','min_time_s','max_time_s','T_tolerance_K','C_atol_mol_m3','C_rtol','consecutive_windows'}
    if set(spec)!=expected:raise ValueError('Unexpected/missing study keys')
    tmp={k:v for k,v in spec.items() if k not in ('cases','molar_flow_mol_s')}
    tmp.update(baseline_mol_s=spec['molar_flow_mol_s'],flow_factors=[1.])
    settings=flow_settings(tmp)
    base=read_config(config)
    base['feed']['total_molar_flow_mol_s']=spec['molar_flow_mol_s']
    base['feed']['pressure_bar']=spec['pressure_bar']
    base['cooling']['temperature_K']=spec['coolant_K']
    if not isinstance(spec['cases'],list) or not spec['cases']:raise ValueError('Need nonempty cases')
    names=[];configs=[]
    for case in spec['cases']:
        if not isinstance(case,dict) or set(case)!={'name','initial_mole_fractions'} or not isinstance(case['name'],str) or not case['name'].strip():raise ValueError('Each case needs a name and initial_mole_fractions')
        names.append(case['name'])
        value=case['initial_mole_fractions']
        if value=='feed':value=base['feed']['mole_fractions']
        elif value=='half_feed_half_N2':
            value={k:.5*v for k,v in base['feed']['mole_fractions'].items()};value['N2']=value.get('N2',0)+.5
        initial=validate_initial_composition(value)
        cfg = copy.deepcopy(base)
        cfg['feed']['mole_fractions'] = initial.copy()
        cfg['initial_mole_fractions'] = initial.copy()
        build(cfg);configs.append(cfg)
    if len(set(names))!=len(names):raise ValueError('Case names must be unique')
    return base,settings,configs


def report(root,rows,traces,spec):
    save_json(root/'summary.json',{'settings':spec,'cases':rows,'note':'Initial composition only; feed unchanged. Transient boundary deficit includes storage and is not conversion. Settling check is not ignition delay.'})
    with (root/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for row,(h,p) in zip(rows,traces):
        label=row['name']+(' (not settled)' if not row['settled'] else '')
        axs[0,0].plot(h['time_s'],h['T_max_K']-273.15,label=label)
        axs[0,1].plot(h['time_s'],h['CO2_reaction_rate_over_feed'],label=label)
        axs[1,0].plot(p['z_m'],p['T_K'][-1]-273.15,label=label)
        axs[1,1].plot(h['time_s'],h['T_outlet_cell_K']-273.15,label=label)
    labels=[('Time (s)','Maximum temperature (°C)'),('Time (s)','CO2 reaction rate / inlet CO2 flow'),('z (m)','Final temperature (°C)'),('Time (s)','Outlet temperature (°C)')]
    for ax,(x,y) in zip(axs.flat,labels):ax.set(xlabel=x,ylabel=y);ax.legend();ax.grid(alpha=.25);ax.ticklabel_format(useOffset=False)
    fig.savefig(root/'composition_profiles.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    for ax,key,label in zip(axs,['Tmax_C','conversion','settling_check_time_s'],['Final maximum temperature (°C)','Final CO2 boundary deficit','Settling check time (s)']):
        y=[r[key] if r[key] is not None else np.nan for r in rows]
        ax.bar(range(len(rows)),y,color=['#176b9b' if r['settled'] else '#ce6633' for r in rows])
        ax.set_xticks(range(len(rows)),[r['name'] for r in rows],rotation=25,ha='right');ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
    fig.savefig(root/'composition_summary.png',dpi=160);plt.close(fig)


def execute(config,spec,output):
    base,settings,configs=prepare(config,spec)
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    signature=digest({'base':base,'study':spec});manifest=root/'study_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['signature']!=signature:raise ValueError('Changed settings: use a new output directory')
    save_json(manifest,{'signature':signature,'base':base,'study':spec})
    rows=[];traces=[]
    for i,cfg in enumerate(configs):
        name=spec['cases'][i]['name'];print(f'Initial composition {i+1}/{len(configs)}: {name}',flush=True)
        scan=Scan(cfg,settings,root/f'case_{i:02d}')
        row=scan.case(spec['coolant_K'],None,name)
        row.update(name=name,initial_mole_fractions=cfg['initial_mole_fractions'],feed_mole_fractions=cfg['feed']['mole_fractions'],molar_flow_mol_s=spec['molar_flow_mol_s'],nominal_pressure_bar=spec['pressure_bar'])
        h,p=collect(row)
        parts=[]
        for j,marker in enumerate(sorted(Path(row['restart']).parent.parent.glob('chunk_*/complete.json'))):
            with np.load(marker.parent/'reactor_1d.npz') as d:parts.extend(d['CO2_reaction_rate_over_feed'][0 if j==0 else 1:].tolist())
        h['CO2_reaction_rate_over_feed']=np.array(parts)
        assert len(parts)==len(h['time_s'])
        np.savez_compressed(root/f'case_{i:02d}'/'startup_history.npz',**h)
        rows.append(row);traces.append((h,p));report(root,rows,traces,spec)
        if not row['settled']:print('Not settled: recorded; proceeding to next independent case.',flush=True)
    print(f'Completed. Results: {root}',flush=True)
    return rows


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/koschany_1d_fast.json')
    p.add_argument('--study',default='configs/initial_composition_cases.json')
    p.add_argument('--output-dir',default='results/initial_composition_Nz64')
    a=p.parse_args();execute(a.config,json.loads(Path(a.study).read_text()),a.output_dir)

if __name__=='__main__':main()
