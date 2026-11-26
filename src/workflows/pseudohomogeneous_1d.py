"""One axial FV state, shared gas/solid T, integral-Thiele catalyst closure."""
from pathlib import Path
import copy
import json
from time import perf_counter
import numpy as np
from scipy.integrate import solve_ivp
from src.workflows.transient_simulation import read_config as read_legacy_config
from src.workflows.reactor_factory import build_reactor, options_from_config
from src.models.reactor_2d.solvers.transient._enthalpy_rhs import EnthalpyErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._pellet_integral import IntegralThiele
from src.models.reactor_2d.solvers.transient._state import pack_state, unpack_state
from src.postprocessing.excel_export import write_numeric_workbook


def validate_initial_composition(value):
    species = ('CO2','H2','CH4','H2O','N2')
    if not isinstance(value,dict) or not value or set(value)-set(species):
        raise ValueError('Initial mole fractions must use CO2,H2,CH4,H2O,N2')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or v<0 for v in value.values()):
        raise ValueError('Initial mole fractions must be finite and nonnegative')
    if not np.isclose(sum(value.values()),1.,rtol=0,atol=1e-10):
        raise ValueError('Initial mole fractions must sum to one')
    return {k:float(value.get(k,0))/sum(value.values()) for k in species}


def read_config(source):
    cfg = copy.deepcopy(source) if isinstance(source,dict) else json.loads(Path(source).read_text())
    if cfg.pop('model', None) != 'pseudohomogeneous_1d_integral_thiele':
        raise ValueError('Wrong 1D model configuration')
    initial=cfg.pop('initial_mole_fractions',None)
    if initial is not None: initial=validate_initial_composition(initial)
    from src.chemistry.koschany import validate
    kinetic = cfg.get('kinetics', {})
    name = kinetic.get('model', 'project_default')
    if name not in ('project_default', 'koschany_lhhw'):
        raise ValueError(f'Unknown kinetic model: {name}')
    koschany = validate(kinetic) if name == 'koschany_lhhw' else None
    if koschany is not None:
        cfg['kinetics'] = {'catalyst_density_kg_m3': koschany['catalyst_density_kg_m3'],
                           'reversible': koschany['reversible']}
    else:
        cfg.get('kinetics', {}).pop('model', None)
    nz = cfg['reactor']['Nz']
    if type(nz) is not int or not 2 <= nz <= 2048:
        raise ValueError('Nz must be an integer in [2,2048]')
    if cfg['reactor']['Nr'] != 1:
        raise ValueError('1D requires Nr=1 (one cross-section average)')
    if cfg['pellet']['film_mass_transfer']:
        raise ValueError('Pseudo-homogeneous mode assumes negligible external film resistance')
    if cfg['thermal']['initial_solid_temperature_K'] != cfg['feed']['temperature_K']:
        raise ValueError('Single initial temperature must equal the feed temperature')
    if cfg['boundary']['inlet_flow_mode'] != 'fixed_molar_flow':
        raise ValueError('This 1D workflow uses fixed molar feed')
    # Reuse physical validation, replacing only legacy 2D grid bounds.
    cfg['reactor'].update(Nz=2,Nr=2)
    reference = cfg.pop('transport_reference', None)
    if reference is not None:
        if set(reference) != {'temperature_K', 'pressure_bar', 'mole_fractions'}:
            raise ValueError('transport_reference requires temperature_K, pressure_bar and mole_fractions')
        reference['mole_fractions'] = validate_initial_composition(reference['mole_fractions'])
        if not all(np.isfinite(reference[k]) and reference[k] > 0 for k in ('temperature_K','pressure_bar')):
            raise ValueError('Transport reference temperature and pressure must be positive')
    table = cfg['thermal'].pop('solid_cp_table_K_J_kg_K', None)
    dispersion = cfg.pop('axial_dispersion_model', 'scaled')
    if dispersion not in ('scaled', 'edwards_richardson'):
        raise ValueError('Unknown axial_dispersion_model')
    thermal_model = cfg.pop('axial_thermal_conductivity_model', None)
    if thermal_model is not None and thermal_model not in ('specchia', 'scaled'):
        raise ValueError('Unknown axial_thermal_conductivity_model')
    axial_transport = cfg.pop('transport', None)
    if axial_transport is not None:
        keys = {'axial_species_diffusivity_m2_s', 'axial_thermal_conductivity_W_m_K'}
        if not isinstance(axial_transport, dict) or set(axial_transport) != keys:
            raise ValueError('1D transport must specify exactly: ' + ', '.join(sorted(keys)))
        for key, value in axial_transport.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                raise ValueError('Invalid transport coefficient: ' + key)
    cfg = read_legacy_config(cfg)
    cfg['axial_dispersion_model'] = dispersion
    if thermal_model is not None:
        cfg['axial_thermal_conductivity_model'] = thermal_model
    if axial_transport is not None:
        cfg['transport'] = axial_transport
    if reference is not None:
        cfg['transport_reference'] = reference
    if table is not None:
        values = np.asarray(table, dtype=float)
        if (values.ndim != 2 or values.shape[1] != 2 or len(values) < 2
                or not np.all(np.isfinite(values)) or np.any(values <= 0)
                or np.any(np.diff(values[:, 0]) <= 0)):
            raise ValueError('Expected increasing [T_K, cp_J_kg_K] pairs with positive finite values')
        cfg['thermal']['solid_cp_table_K_J_kg_K'] = values.tolist()
    cfg['reactor'].update(Nz=nz,Nr=1)
    cfg['model']='pseudohomogeneous_1d_integral_thiele'
    if koschany is not None: cfg['kinetics'] = koschany
    if initial is not None: cfg['initial_mole_fractions']=initial
    return cfg


class PseudoHomogeneous1DRHS(EnthalpyErgunEOSSpatialRHS):
    def __init__(self,model,rate_function=None,initial_mole_fractions=None):
        if model.inputs.grid.Nr != 1:
            raise ValueError('Only one cross-sectional state is permitted')
        super().__init__(model, outlet_pressure_Pa=model.inputs.grid.transient_mol.outlet_pressure_Pa)
        self.pellet = IntegralThiele(model,model.inputs.grid.transient_mol.pellet_effective_diffusivity_m2_s, rate_function=rate_function)
        # U is a bulk-to-coolant overall coefficient in 1D. No artificial
        # half-radius radial conduction resistance from a one-cell 2D mesh.
        self.wall_h_eff = self.hwall
        self.wall_av = 2/model.inputs.geometry.radius_m
        self.initial_mole_fractions=initial_mole_fractions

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

    def initial_fields(self):
        c,t=super().initial_fields()
        if self.initial_mole_fractions is not None:
            x=np.array([self.initial_mole_fractions[k] for k in self.model.species_order])
            if np.array_equal(x,self.flow.xin): return c,t
            # Preserve the same total concentration and hence P(z),T(z).
            c=x[:,None,None]*c.sum(axis=0)[None,:,:]
        return c,t

    def reaction_sources(self,c,temp,pressure_by_z=None):
        if not self.reaction_enabled:
            return np.zeros_like(c),np.zeros_like(temp)
        rates,self.last_eta,self.last_phi,self.last_intrinsic = self.pellet.evaluate(c,temp)
        self.last_rate_mol_m3_s=rates
        sources=(1-self.eps)*self.model.stoichiometric_vector[:,None,None]*rates[None,:,:]
        # Formation energies are already included in the conservative U balance.
        return sources,np.zeros_like(temp)


def build(config):
    cfg=read_config(config)
    construction=copy.deepcopy(cfg)
    dispersion = construction.pop("axial_dispersion_model")
    thermal_model = construction.pop('axial_thermal_conductivity_model', 'specchia')
    axial_transport = construction.pop('transport', None)
    construction.pop("initial_mole_fractions",None)
    rate_function=None
    if cfg['kinetics'].get('model') == 'koschany_lhhw':
        from src.chemistry.koschany import KoschanyRate
        from src.workflows.transient_simulation import PHYSICAL_DEFAULTS
        rate_function=KoschanyRate(cfg['kinetics'])
        construction['kinetics']={**PHYSICAL_DEFAULTS['kinetics'],
            'catalyst_density_kg_m3': cfg['kinetics']['catalyst_density_kg_m3'],
            'reversible': cfg['kinetics']['reversible']}
    reference = construction.pop('transport_reference', None)
    table = construction['thermal'].pop('solid_cp_table_K_J_kg_K', None)
    opts=options_from_config(construction)
    opts.update(pellet='none',film=False,energy_model='enthalpy')
    model=build_reactor(**opts)
    # Use one internally consistent set of atomic weights in this new workflow.
    # The legacy rounded species masses give nu dot M = -1e-5 kg/mol.
    from dataclasses import replace
    C,H,O,N=0.012011,0.001008,0.015999,0.014007
    masses={'CO2':C+2*O,'H2':2*H,'CH4':C+4*H,'H2O':2*H+O,'N2':2*N}
    for name,mass in masses.items():
        model.catalog.species[name]=replace(model.catalog.species[name],molecular_weight_kg_per_mol=mass)
    if axial_transport is not None:
        model.inputs = replace(model.inputs, grid=replace(model.inputs.grid,
            transport=replace(model.inputs.grid.transport, **axial_transport)))
    operator = PseudoHomogeneous1DRHS(model,rate_function=rate_function,initial_mole_fractions=cfg.get("initial_mole_fractions"))
    operator.axial_dispersion_model = dispersion
    operator.axial_thermal_conductivity_model = thermal_model
    if reference is not None:
        from src.chemistry import RGAS
        temp = reference['temperature_K']
        x = np.array([reference['mole_fractions'][name] for name in model.species_order])
        cref = x * reference['pressure_bar'] * 1e5 / (RGAS * temp)
        for transport in (operator.flow.transport, operator.pellet.transport):
            mu_feed, _, _ = transport.reference
            _, k_ref, d_ref = transport.evaluate(cref, temp)
            transport.reference = mu_feed, k_ref, d_ref
    if table is not None:
        operator.set_solid_cp_table(table)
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
    # Resolve the rapid start-up as well as the slower thermal evolution.
    early_end=min(0.1,tm['t_end_s'])
    times=np.unique(np.r_[np.linspace(0,tm['t_end_s'],tm['outputs']),
                          np.geomspace(early_end*1e-5,early_end,31)])
    c0,t0=op.initial_fields() if restart is None else load_restart(restart,cfg,model,op)
    start=perf_counter()
    sol=solve_ivp(op,(0,times[-1]),pack_state(c0,t0),method='BDF',
                  t_eval=times,rtol=tm['rtol'],atol=tm['atol'],
                  max_step=tm['max_step_s'] or np.inf,jac_sparsity=op.jac_sparsity())
    if not sol.success: raise RuntimeError(sol.message)
    state=sol.y.T.reshape(len(times),op.ns+1,op.nz,1)
    C=state[:,:op.ns,:,0]; T=state[:,op.ns,:,0]
    if C.min() < -10*tm['atol'] or T.min()<250:
        raise RuntimeError('Solution left physical/thermochemical range; tighten tolerances')
    nt=len(times); eta=np.empty_like(T); phi=np.empty_like(T); rate=np.empty_like(T)
    pressure=np.empty_like(T); velocity=np.empty((nt,op.nz+1))
    pin=np.empty(nt); fout=np.empty(nt); inventory=np.empty(nt); reacted=np.empty(nt)
    mass_defect=np.empty(nt); energy_defect=np.empty(nt); wall=np.empty(nt)
    area=model.inputs.geometry.cross_section_area_m2; vol=area*op.dz
    mw=op.flow.masses
    for j in range(nt):
        c=C[j,:,:,None]; t=T[j,:,None]
        dc,dt=op.terms(c,t)
        eta[j]=op.last_eta[:,0]; phi[j]=op.last_phi[:,0]; rate[j]=op.last_rate_mol_m3_s[:,0]
        snap=op.last_flow_snapshot
        pressure[j]=snap.axial_pressure_Pa; velocity[j]=snap.face_velocity_m_s; pin[j]=snap.inlet_pressure_Pa
        adv,dax,rad=op._transport_fluxes(c,snap.face_velocity_m_s); flux=adv+dax
        fout[j]=area*flux[0,-1,0]
        inventory[j]=op.eps*vol*C[j,0].sum()
        reacted[j]=(1-op.eps)*vol*rate[j].sum()
        # Independent telescoping mass check with molecular weights.
        mass_storage=op.eps*vol*np.sum(dc*mw[:,None,None])
        net_mass=area*np.sum(mw*(flux[:,0,0]-flux[:,-1,0]))
        mass_defect[j]=mass_storage-net_mass
        h,_=op.thermo(t); from src.chemistry import RGAS
        dU=op.last_energy_terms['solid_and_gas_cv']*dt+op.eps*np.sum((h-RGAS*t[None,:,:])*dc,axis=0)
        ta,td,tr=op._temperature_faces(t,snap.face_velocity_m_s)
        ha,_=op.thermo(ta); hd,_=op.thermo(td)
        hf=np.sum(ha*adv+hd*dax,axis=0)
        wall[j]=vol*np.sum(op.last_energy_terms['wall_W_m3'])
        # zero conductive boundary flux at both ends in fixed-molar-flow mode
        energy_defect[j]=vol*np.sum(dU)-(area*(hf[0,0]-hf[-1,0])+wall[j])
    fin=op.flow.nominal_molar_flow_mol_s*op.flow.xin[0]
    history={'time_s':times,'T_max_K':T.max(axis=1),'T_mean_K':T.mean(axis=1),
             'T_outlet_cell_K':T[:,-1],'CO2_boundary_deficit':1-fout/fin,
             'CO2_reaction_rate_over_feed':reacted/fin,'CO2_inventory_mol':inventory,
             'CO2_outlet_mol_s':fout,'eta_min':eta.min(axis=1),'eta_max':eta.max(axis=1),
             'inlet_pressure_bar':pin/1e5,'wall_heat_into_bed_W':wall,
             'mass_balance_residual_kg_s':mass_defect,'energy_balance_residual_W':energy_defect}
    arrays={'time_s':times,'z_m':op.z,'T_K':T,'C_mol_m3':C,'eta':eta,'phi_R':phi,
            'rate_mol_m3cat_s':rate,'pressure_Pa':pressure,'velocity_faces_m_s':velocity,**history}
    target=Path(cfg['output']['directory']); target.mkdir(parents=True,exist_ok=True)
    prefix=target/cfg['output']['basename']
    summary={'configuration':cfg,'nfev':sol.nfev,'seconds':perf_counter()-start,
             'T_max_final_K':float(T[-1].max()),'CO2_boundary_deficit_final':float(1-fout[-1]/fin),
             'min_concentration_mol_m3':float(C.min()),
             'max_mass_balance_residual_kg_s':float(abs(mass_defect).max()),
             'max_energy_balance_residual_W':float(abs(energy_defect).max()),
             'note':'Approximate integral-Thiele closure, common local Deff scaled by the gas diffusivity ratio, no external film; U is overall bulk-to-coolant. Transient boundary deficit includes storage.'}
    summary['restart_source'] = str(Path(restart).resolve()) if restart is not None else None
    np.savez_compressed(str(prefix)+'.npz',species_order=np.asarray(model.species_order),**arrays)
    Path(str(prefix)+'.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    final={'z_m':op.z,'T_K':T[-1],'eta':eta[-1],'phi_R':phi[-1],'pressure_bar':pressure[-1]/1e5}
    for i,name in enumerate(model.species_order):final['C_'+name+'_mol_m3']=C[-1,i]
    write_numeric_workbook(str(prefix)+'.xlsx',{'History':history,'Final profiles':final})
    if plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(
            2, 2,
            figsize=(10, 7),
            layout='constrained'
        )

        # Temperature history
        ax[0, 0].plot(
            times,
            history['T_max_K'] - 273.15,
            label='Maximum'
        )
        ax[0, 0].plot(
            times,
            T[:, -1] - 273.15,
            label='Outlet cell'
        )
        ax[0, 0].legend()
        ax[0, 0].set(
            xlabel='Time (s)',
            ylabel='Temperature (°C)'
        )

        # Temperature profiles at selected times
        snapshot_times = [0, 10, 20, 30, 40, 100]

        snapshot_indices = np.unique([
            int(np.argmin(np.abs(times - t)))
            for t in snapshot_times
            if times[0] <= t <= times[-1]
        ])

        for j in snapshot_indices:
            ax[0, 1].plot(
                op.z,
                T[j] - 273.15,
                label=f'{times[j]:.3g} s'
            )

        ax[0, 1].legend()
        ax[0, 1].set(
            xlabel='z (m)',
            ylabel='Temperature (°C)'
        )

        # CO2 conversion indicators
        ax[1, 0].plot(
            times,
            history['CO2_boundary_deficit'],
            label='Boundary deficit'
        )
        ax[1, 0].plot(
            times,
            reacted / fin,
            label='Reaction / feed'
        )
        ax[1, 0].legend()
        ax[1, 0].set(
            xlabel='Time (s)',
            ylabel='CO2 fraction'
        )

        # Final effectiveness factor
        ax[1, 1].plot(op.z, eta[-1])
        ax[1, 1].set(
            xlabel='z (m)',
            ylabel='Final effectiveness factor'
        )

        for a in ax.flat:
            a.grid(alpha=0.25)

        fig.savefig(str(prefix) + '.png', dpi=150)
        plt.close(fig)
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
