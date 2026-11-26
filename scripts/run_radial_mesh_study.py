"""Compare radial grading at fixed physics/Nz; no claim of reference convergence."""
import argparse
import copy
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.workflows.pseudohomogeneous_2d import read_config, run
from src.models.reactor_2d.solvers.transient.conservative_restriction import conservative_restrict

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/bremer_radial_Nr16_100s.json')
    p.add_argument('--output', default='results/radial_mesh_study')
    p.add_argument('--nr', type=int, default=16)
    p.add_argument('--power', type=float, default=1.5)
    p.add_argument('--references', type=int, nargs=2, default=[32,64])
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--analyze-only', action='store_true')
    p.add_argument('--no-plots', action='store_true')
    a = p.parse_args()
    if not 2 <= a.nr < a.references[0] < a.references[1] <= 256:
        p.error('Need 2 <= nr < reference1 < reference2 <= 256')
    if not np.isfinite(a.power) or not 1 < a.power <= 4:
        p.error('Need 1 < power <= 4')
    base = read_config(ROOT/a.config)
    out = ROOT/a.output
    if a.smoke:
        out = out/'smoke'
        base['reactor']['Nz'] = 8
        base['time'].update(t_end_s=.1, outputs=4)
        a.nr, a.references = 4, [6,8]
    out.mkdir(parents=True, exist_ok=True)
    specs = [(m,a.nr) for m in ('uniform','wall','axis','both')]
    specs += [('uniform',n) for n in a.references]
    cases=[]
    for mode,n in specs:
        name=f'{mode}_Nr{n}'
        cfg=copy.deepcopy(base)
        cfg['reactor'].update(Nr=n,radial_grid_mode=mode,
                              radial_stretch_power=1. if mode=='uniform' else a.power)
        cfg['output'].update(directory=str(out/name),basename='solution')
        cfg=read_config(cfg)
        digest=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        folder=out/name; folder.mkdir(exist_ok=True)
        stamp=folder/'completed.sha256'
        result=folder/'solution.npz'
        if result.exists() and (not stamp.exists() or stamp.read_text()!=digest):
            raise RuntimeError(f'Config mismatch or incomplete run in {folder}; choose a new --output')
        (folder/'config.json').write_text(json.dumps(cfg,indent=2))
        if not a.prepare_only and not a.analyze_only and not result.exists():
            run(cfg, plots=False)
            stamp.write_text(digest)
        cases.append((name,cfg,folder))
    (out/'study.json').write_text(json.dumps({'cases':[n for n,_,_ in cases],
        'note':'Reference convergence must be judged from reference_check.csv. Physics and Nz unchanged.',
        'power':a.power},indent=2))
    if a.prepare_only: print('Prepared:',out); return
    data={}
    for name,cfg,folder in cases:
        with np.load(folder/'solution.npz') as z:
            data[name]={k:z[k] for k in z.files if k!='species_order'}
    refname=cases[-1][0]; ref=data[refname]
    zfaces=np.linspace(0,base['reactor']['length_m'],base['reactor']['Nz']+1)
    rows=[]
    for name,cfg,folder in cases:
        d=data[name]
        if not np.array_equal(d['time_s'],ref['time_s']):
            raise ValueError('Saved times differ; cannot compare histories')
        w=np.diff(d['r_edges_m']**2)/d['r_edges_m'][-1]**2
        projected=conservative_restrict(ref['T_K'], fine_z_faces=zfaces, fine_r_faces=ref['r_edges_m'], coarse_z_faces=zfaces, coarse_r_faces=d['r_edges_m'])
        delta=d['T_K']-projected
        l2=np.sqrt(np.mean(np.sum(delta**2*w,axis=-1),axis=-1))
        summary=json.loads((folder/'solution.json').read_text())
        rows.append(dict(case=name,Nr=len(w),power=cfg['reactor']['radial_stretch_power'],
            min_dr_m=float(np.diff(d['r_edges_m']).min()),max_dr_m=float(np.diff(d['r_edges_m']).max()),
            Tmax_K=float(d['T_max_K'][-1]),X_CO2=float(d['CO2_boundary_deficit'][-1]),
            Q_wall_out_W=float(-d['wall_heat_into_bed_W'][-1]),seconds=summary['seconds'],
            final_projected_L2_K=float(l2[-1]),history_max_projected_L2_K=float(l2.max()),
            final_projected_Linf_K=float(abs(delta[-1]).max()),
            history_max_Tmax_difference_K=float(abs(d['T_max_K']-ref['T_max_K']).max()),
            final_Tmax_difference_K=float(d['T_max_K'][-1]-ref['T_max_K'][-1]),
            final_conversion_difference_pp=float(100*(d['CO2_boundary_deficit'][-1]-ref['CO2_boundary_deficit'][-1])),
            final_wall_heat_difference_W=float(-d['wall_heat_into_bed_W'][-1]+ref['wall_heat_into_bed_W'][-1])))
    write_csv(out/'comparison.csv', rows)
    write_csv(out/'reference_check.csv',[rows[-2]])
    if not a.no_plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        iz=int(np.unravel_index(ref['T_K'][-1].argmax(),ref['T_K'][-1].shape)[0])
        for name,_,_ in cases:
            d=data[name];w=np.diff(d['r_edges_m']**2)/d['r_edges_m'][-1]**2
            axs[0,0].plot(d['r_m'],d['T_K'][-1,iz],'.-',label=name)
            axs[0,1].plot(d['z_m'],d['T_K'][-1]@w,label=name)
            axs[1,0].plot(d['time_s'],d['T_max_K'],label=name)
            axs[1,1].plot(d['time_s'],-d['wall_heat_into_bed_W'],label=name)
        for ax,x,y in zip(axs.flat,['r (m)','z (m)','Time (s)','Time (s)'],
                         ['T at common z (K)','Area mean T (K)','Maximum T (K)','Outward wall heat (W)']):
            ax.set(xlabel=x,ylabel=y);ax.grid(alpha=.25);ax.legend(fontsize=7)
        fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
        fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
        for i,(name,_,_) in enumerate(cases):
            edges=data[name]['r_edges_m']/ref['r_edges_m'][-1]
            ax.plot(edges,np.full_like(edges,i),'|',markersize=20)
        ax.set(yticks=range(len(cases)),yticklabels=[n for n,_,_ in cases],xlabel='r/R',title='Radial faces')
        fig.savefig(out/'mesh_faces.png',dpi=170);plt.close(fig)
    print('Results:',out)
    print('Check reference_check.csv before treating the finest mesh as a reference.')
if __name__=='__main__': main()
