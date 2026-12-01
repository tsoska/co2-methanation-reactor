"""One axial FV state, shared gas/solid T, integral-Thiele catalyst closure."""
from pathlib import Path
import copy
import json
from time import perf_counter
import numpy as np
from src.pseudohomogeneous.integration import integrate_1d
from src.pseudohomogeneous.diagnostics import diagnostics_1d
from src.pseudohomogeneous.outputs import write_outputs
from src.pseudohomogeneous.plots import plot_1d
from src.postprocessing.excel_export import write_numeric_workbook


from src.workflows.pseudohomogeneous_common import (
    IntegralThieleRHS, build_common, load_input, output_times, validate_common,
    validate_initial_composition,
)


def read_config(source):
    cfg = load_input(source)
    model = cfg.pop('model', None)
    if model != 'pseudohomogeneous_1d_integral_thiele':
        raise ValueError('Wrong 1D model configuration')
    if cfg['reactor']['Nr'] != 1:
        raise ValueError('1D requires Nr=1 (one cross-section average)')
    cfg = validate_common(cfg)
    cfg['reactor']['Nr'] = 1
    cfg['model'] = model
    return cfg


class PseudoHomogeneous1DRHS(IntegralThieleRHS):
    def __init__(self,model,rate_function=None,initial_mole_fractions=None):
        if model.inputs.grid.Nr != 1:
            raise ValueError('Only one cross-sectional state is permitted')
        super().__init__(model, rate_function, initial_mole_fractions)
        # U is a bulk-to-coolant overall coefficient in 1D. No artificial
        # half-radius radial conduction resistance from a one-cell 2D mesh.
        self.wall_h_eff = self.hwall
        self.wall_av = 2/model.inputs.geometry.radius_m

    axial_dispersion_model = 'scaled'

    def _axial_dispersion_faces(self, vel):
        if self.axial_dispersion_model == 'scaled':
            return super()._axial_dispersion_faces(vel)
        molecular = self.flow.transport.reference[2] * self.flow.d_ratio
        molecular_face = 0.5 * (molecular[:-1] + molecular[1:])
        # Edwards and Richardson (1968), doi:10.1016/0009-2509(68)87056-3.
        # Interstitial velocity; the conservative flux separately includes voidage.
        speed_length = np.abs(vel[1:-1, None]) * self.d_particle / self.eps
        return 0.73 * molecular_face + 0.5 * speed_length**2 / (speed_length + 9.7 * molecular_face)


def build(config):
    cfg=read_config(config)
    cfg, model, operator = build_common(cfg, PseudoHomogeneous1DRHS)
    operator.axial_dispersion_model = cfg['axial_dispersion_model']
    operator.axial_thermal_conductivity_model = cfg.get('axial_thermal_conductivity_model', 'specchia')
    return cfg, model, operator


def load_restart(path, cfg, model, op):
    """Restore all species and temperature; never interpolate a different mesh."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        z = data['z_m']
        c = data['C_mol_m3'][-1].copy()
        t = data['T_K'][-1].copy()
        if z.shape != op.z.shape or not np.allclose(z, op.z, rtol=0, atol=1e-12):
            raise ValueError('Restart axial mesh differs from current configuration')
        if c.shape != (op.ns, op.nz) or t.shape != (op.nz,):
            raise ValueError('Restart field dimensions do not match the 1D model')
        if 'species_order' in data:
            if list(data['species_order']) != list(model.species_order):
                raise ValueError('Restart species order differs')
        else:
            # Legacy 1D output used this fixed order, but require its metadata.
            metadata = json.loads(path.with_suffix('.json').read_text())
            if metadata['configuration'].get('model') != cfg['model'] or list(model.species_order) != ['CO2','H2','CH4','H2O','N2']:
                raise ValueError('Unrecognized legacy restart format')
        if not np.isfinite(c).all() or not np.isfinite(t).all() or c.min() < -10*cfg['time']['atol'] or t.min() < 250:
            raise ValueError('Restart contains invalid concentrations or temperatures')
    return c[:, :, None], t[:, None]


def run(config,plots=True,restart=None,output_dir=None,coolant_K=None):
    config = read_config(config)
    if output_dir is not None: config['output']['directory'] = str(output_dir)
    if coolant_K is not None: config['cooling']['temperature_K'] = float(coolant_K)
    cfg,model,op=build(config)
    destination = Path(cfg['output']['directory']) / (cfg['output']['basename']+'.npz')
    if restart is not None and Path(restart).resolve() == destination.resolve():
        raise ValueError('Use a different --output-dir to preserve the restart source')
    tm=cfg['time']
    times=output_times(tm)
    c0,t0=op.initial_fields() if restart is None else load_restart(restart,cfg,model,op)
    sol, C, T, start = integrate_1d(op, tm, times, c0, t0)
    arrays, sheets = diagnostics_1d(model, op, times, C, T)
    target=Path(cfg['output']['directory']); target.mkdir(parents=True,exist_ok=True)
    prefix=target/cfg['output']['basename']
    summary={'configuration':cfg,'nfev':sol.nfev,'seconds':perf_counter()-start,
             'T_max_final_K':float(T[-1].max()),'CO2_boundary_deficit_final':float(arrays['CO2_boundary_deficit'][-1]),
             'min_concentration_mol_m3':float(C.min()),
             'max_mass_balance_residual_kg_s':float(abs(arrays['mass_balance_residual_kg_s']).max()),
             'max_energy_balance_residual_W':float(abs(arrays['energy_balance_residual_W']).max()),
             'note':'Approximate integral-Thiele closure, common local Deff scaled by the gas diffusivity ratio, no external film; U is overall bulk-to-coolant. Transient boundary deficit includes storage.'}
    summary['restart_source'] = str(Path(restart).resolve()) if restart is not None else None
    write_outputs(prefix, model.species_order, arrays, summary, sheets)
    if plots:
        plot_1d(prefix, arrays)
    print(f'1D Nz={op.nz}, t={times[-1]} s: Tmax={T[-1].max():.5f} K, nfev={sol.nfev}, {summary["seconds"]:.2f}s',flush=True)
    return arrays,summary


def study(source,plots=True):
    path=Path(source); spec=json.loads(path.read_text())
    base=read_config(path.parent/spec['base_config'])
    kind=spec['parameter']; values=spec['values']
    if kind not in ('Nz','tolerance_factor','max_step_s') or len(values)<3:
        raise ValueError('Need >=3 levels for Nz, tolerance_factor or max_step_s')
    if any(not np.isfinite(v) or v<=0 for v in values):raise ValueError('Invalid study levels')
    if (kind=='Nz' and any(a>=b for a,b in zip(values,values[1:]))) or (kind!='Nz' and any(a<=b for a,b in zip(values,values[1:]))):
        raise ValueError('List levels coarse-to-fine, reference LAST')
    root=Path(spec['output_directory']); root.mkdir(parents=True,exist_ok=True)
    cases=[]
    for i,value in enumerate(values):
        cfg=copy.deepcopy(base)
        if kind=='Nz':cfg['reactor']['Nz']=value
        elif kind=='tolerance_factor':
            cfg['time']['rtol']*=value; cfg['time']['atol']*=value
        else:cfg['time']['max_step_s']=value
        cfg['output']['directory']=str(root/f'case_{i:02d}')
        cases.append(run(cfg,plots=plots))
    ref=cases[-1][0]; rows=[]
    for value,(data,summary) in zip(values,cases):
        nz=len(data['z_m']); nf=len(ref['z_m'])
        # Exact FV overlap projection from fine cells to coarse cells.
        a=np.linspace(0,1,nz+1); b=np.linspace(0,1,nf+1)
        w=np.maximum(0,np.minimum(a[1:,None],b[None,1:])-np.maximum(a[:-1,None],b[None,:-1]))*nz
        tref=ref['T_K']@w.T; cref=np.einsum('tsj,ij->tsi',ref['C_mol_m3'],w)
        row={'level':value,'Nz':nz,'rtol':summary['configuration']['time']['rtol'],
             'T_Linf_all_times_K':float(np.max(abs(data['T_K']-tref))),
             'T_L2_all_times_K':float(np.sqrt(np.mean((data['T_K']-tref)**2))),
             'C_Linf_all_species_times_mol_m3':float(np.max(abs(data['C_mol_m3']-cref))),
             'boundary_deficit_Linf':float(np.max(abs(data['CO2_boundary_deficit']-ref['CO2_boundary_deficit']))),
             'Tmax_history_Linf_K':float(np.max(abs(data['T_max_K']-ref['T_max_K']))),
             'seconds':summary['seconds']}
        rows.append(row)
    (root/'convergence.json').write_text(json.dumps({'parameter':kind,'reference':values[-1],'rows':rows,'note':'Errors versus finest tested case, not exact solution; all saved times included.'},indent=2))
    write_numeric_workbook(root/'convergence.xlsx',{'Convergence':{k:[r[k] for r in rows] for k in rows[0]}})
    if plots:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for value,(data,_) in zip(values,cases):
            ax[0].plot(data['z_m'],data['T_K'][-1]-273.15,label=str(value))
            ax[1].plot(data['time_s'],data['CO2_boundary_deficit'],label=str(value))
        ax[0].set(xlabel='z (m)',ylabel='Final temperature (°C)');ax[1].set(xlabel='Time (s)',ylabel='CO2 boundary deficit')
        for a in ax:a.legend(title=kind);a.grid(alpha=.25)
        fig.savefig(root/'convergence.png',dpi=150);plt.close(fig)
    return rows
