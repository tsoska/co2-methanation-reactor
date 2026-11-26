"""Axisymmetric axial/radial FV states, shared gas/solid T, integral-Thiele catalyst closure."""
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
    from src.workflows.pseudohomogeneous_1d import read_config as read_1d
    cfg = copy.deepcopy(source) if isinstance(source, dict) else json.loads(Path(source).read_text())
    if cfg.get('model') != 'pseudohomogeneous_2d_integral_thiele':
        raise ValueError('Expected pseudohomogeneous_2d_integral_thiele config')
    method=cfg['time'].pop('method','Radau')
    if method not in ('BDF','Radau'):
        raise ValueError('time.method must be BDF or Radau')
    pressure_atol=cfg['time'].pop('pressure_atol_Pa',1e-4)
    if isinstance(pressure_atol,bool) or not isinstance(pressure_atol,(int,float)) or not np.isfinite(pressure_atol) or pressure_atol<=0:
        raise ValueError('Positive finite pressure_atol_Pa required')
    grid_mode = cfg['reactor'].pop('radial_grid_mode', 'wall')
    if grid_mode not in ('uniform','wall','axis','both'):
        raise ValueError('radial_grid_mode must be uniform, wall, axis or both')
    nr = cfg['reactor']['Nr']
    if type(nr) is not int or not 2 <= nr <= 256:
        raise ValueError('2D requires integer Nr in [2,256]')
    if cfg.get('axial_thermal_conductivity_model', 'scaled') != 'scaled':
        raise ValueError('2D axial conductivity currently supports only the scaled closure')
    cfg.pop('axial_thermal_conductivity_model', None)
    if cfg.get('axial_dispersion_model', 'scaled') != 'scaled':
        raise ValueError('2D axial dispersion currently supports only the scaled closure')
    transport = cfg.pop('transport')
    keys = {'axial_species_diffusivity_m2_s', 'radial_species_diffusivity_m2_s',
            'axial_thermal_conductivity_W_m_K', 'radial_thermal_conductivity_W_m_K'}
    if set(transport) != keys:
        raise ValueError('transport must specify exactly: ' + ', '.join(sorted(keys)))
    for key, value in transport.items():
        if isinstance(value, bool) or not isinstance(value, (int,float)) or not np.isfinite(value) or value < 0:
            raise ValueError('Invalid transport coefficient: ' + key)
    if transport['radial_thermal_conductivity_W_m_K'] <= 0:
        raise ValueError('Positive radial thermal conductivity required')
    cfg['model'] = 'pseudohomogeneous_1d_integral_thiele'
    cfg['reactor']['Nr'] = 1
    cfg = read_1d(cfg)
    if cfg['feed']['mole_fractions']['CO2'] <= 0:
        raise ValueError('Positive CO2 feed required for conversion diagnostics')
    cfg['model'] = 'pseudohomogeneous_2d_integral_thiele'
    cfg['reactor']['Nr'] = nr
    cfg['reactor']['radial_grid_mode'] = grid_mode
    cfg['transport'] = transport
    cfg['time']['method'] = method
    cfg['time']['pressure_atol_Pa'] = pressure_atol
    return cfg


from src.workflows.pressure_flow_2d import LocalPressureFlow, LocalTransportMixin


class PseudoHomogeneous2DRHS(LocalTransportMixin, EnthalpyErgunEOSSpatialRHS):
    def __init__(self,model,rate_function=None,initial_mole_fractions=None):
        if model.inputs.grid.Nr < 2:
            raise ValueError('2D requires Nr >= 2')
        super().__init__(model, outlet_pressure_Pa=model.inputs.grid.transient_mol.outlet_pressure_Pa)
        self.flow = LocalPressureFlow(model,self)
        self.pellet = IntegralThiele(model,model.inputs.grid.transient_mol.pellet_effective_diffusivity_m2_s, rate_function=rate_function)
        self.initial_mole_fractions=initial_mole_fractions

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
    construction.pop("initial_mole_fractions",None)
    rate_function=None
    if cfg['kinetics'].get('model') == 'koschany_lhhw':
        from src.chemistry.koschany import KoschanyRate
        from src.workflows.transient_simulation import PHYSICAL_DEFAULTS
        rate_function=KoschanyRate(cfg['kinetics'])
        construction['kinetics']={**PHYSICAL_DEFAULTS['kinetics'],
            'catalyst_density_kg_m3': cfg['kinetics']['catalyst_density_kg_m3'],
            'reversible': cfg['kinetics']['reversible']}
    transport=construction.pop('transport')
    grid_mode=construction['reactor'].pop('radial_grid_mode')
    reference = construction.pop('transport_reference', None)
    table = construction['thermal'].pop('solid_cp_table_K_J_kg_K', None)
    opts=options_from_config(construction)
    opts.update(pellet='none',film=False,energy_model='enthalpy')
    model=build_reactor(**opts)
    from src.numerics.grids.radial_grid import RadialGrid
    model.radial_grid=RadialGrid.graded(cfg['reactor']['Nr'],
        model.inputs.geometry.radius_m, grid_mode, cfg['reactor']['radial_stretch_power'])
    model.weights=model.radial_grid.area_weights
    from dataclasses import replace
    model.inputs = replace(model.inputs, grid=replace(model.inputs.grid,
        transport=replace(model.inputs.grid.transport, **transport)))
    # Use one internally consistent set of atomic weights in this new workflow.
    # The legacy rounded species masses give nu dot M = -1e-5 kg/mol.
    from dataclasses import replace
    C,H,O,N=0.012011,0.001008,0.015999,0.014007
    masses={'CO2':C+2*O,'H2':2*H,'CH4':C+4*H,'H2O':2*H+O,'N2':2*N}
    for name,mass in masses.items():
        model.catalog.species[name]=replace(model.catalog.species[name],molecular_weight_kg_per_mol=mass)
    operator = PseudoHomogeneous2DRHS(model,rate_function=rate_function,initial_mole_fractions=cfg.get("initial_mole_fractions"))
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


def run(config,plots=True,output_dir=None,coolant_K=None):
    config = read_config(config)
    if output_dir is not None: config['output']['directory'] = str(output_dir)
    if coolant_K is not None: config['cooling']['temperature_K'] = float(coolant_K)
    cfg,model,op=build(config)
    destination = Path(cfg['output']['directory']) / (cfg['output']['basename']+'.npz')
    tm=cfg['time']
    # Resolve the rapid start-up as well as the slower thermal evolution.
    early_end=min(0.1,tm['t_end_s'])
    times=np.unique(np.r_[np.linspace(0,tm['t_end_s'],tm['outputs']),
                          np.geomspace(early_end*1e-5,early_end,31)])
    c0,t0=op.initial_fields()
    from datetime import datetime
    print('Started:',datetime.now().astimezone().isoformat(timespec='seconds'),flush=True)
    print(f'Starting 2D {op.nz} x {op.nr}, t_end={times[-1]:g} s',flush=True)
    from src.workflows.pressure_coordinates_2d import PressureCoordinates
    coordinates=PressureCoordinates(op)
    atol=np.full((op.ns+1,op.nz,op.nr),tm['atol'])
    atol[coordinates.pressure_index]=tm['pressure_atol_Pa']
    start=perf_counter()
    from scipy.integrate import BDF,Radau
    solver_base={'BDF':BDF,'Radau':Radau}[tm['method']]
    class ProgressSolver(solver_base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.report_wall=perf_counter()
            self.report_time=0.
        def step(self):
            message=super().step()
            now=perf_counter()
            if self.status != 'failed' and (now-self.report_wall>=30 or self.t-self.report_time>=10 or self.status=='finished'):
                print(f'Accepted t={self.t:.6g}/{times[-1]:g} s | elapsed={now-start:.1f} s | nfev={self.nfev}',flush=True)
                self.report_wall=now;self.report_time=self.t
            return message
    sol=solve_ivp(coordinates,(0,times[-1]),coordinates.encode(c0,t0),method=ProgressSolver,
                  t_eval=times,rtol=tm['rtol'],atol=atol.ravel(),
                  max_step=tm['max_step_s'] or np.inf,jac=coordinates.jacobian)
    if not sol.success: raise RuntimeError(sol.message)
    state=sol.y.T.reshape(len(times),op.ns+1,op.nz,op.nr)
    C=np.empty((len(times),op.ns,op.nz,op.nr)); T=state[:,op.ns].copy()
    for j in range(len(times)): C[j],_,_=coordinates.decode(sol.y[:,j])
    if not np.isfinite(state).all() or C.min() < -10*tm['atol'] or T.min()<250:
        raise RuntimeError('Solution left physical/thermochemical range; tighten tolerances')
    nt=len(times); eta=np.empty_like(T); phi=np.empty_like(T); rate=np.empty_like(T)
    pressure=np.empty((nt,op.nz)); velocity=np.empty((nt,op.nz+1)); uz=np.empty((nt,op.nz+1,op.nr)); ur=np.empty((nt,op.nz,op.nr+1)); plocal=np.empty_like(T); pin_r=np.empty((nt,op.nr))
    pin=np.empty(nt); fout=np.empty(nt); inventory=np.empty(nt); reacted=np.empty(nt)
    mass_defect=np.empty(nt); energy_defect=np.empty(nt); wall=np.empty(nt); eos=np.empty(nt)
    area=np.pi*op.radial_denominator; vol=area*op.dz
    weights=area/area.sum()
    mw=op.flow.masses
    for j in range(nt):
        c=C[j]; t=T[j]
        dc,dt=op.terms(c,t)
        eta[j]=op.last_eta; phi[j]=op.last_phi; rate[j]=op.last_rate_mol_m3_s
        snap=op.last_flow_snapshot
        from src.chemistry import RGAS
        local_p=RGAS*t*c.sum(axis=0)
        eos[j]=np.max(abs(local_p-snap.axial_pressure_Pa[:,None])/snap.axial_pressure_Pa[:,None])
        pressure[j]=snap.axial_pressure_Pa; velocity[j]=snap.face_velocity_m_s@weights; uz[j]=snap.face_velocity_m_s; ur[j]=snap.radial_face_velocity_m_s; plocal[j]=snap.cell_pressure_Pa; pin_r[j]=snap.inlet_pressure_by_r_Pa; pin[j]=snap.inlet_pressure_Pa
        adv,dax,rad=op._transport_fluxes(c,snap.face_velocity_m_s); flux=adv+dax
        fout[j]=np.sum(area*flux[0,-1])
        inventory[j]=op.eps*np.sum(vol*C[j,0])
        reacted[j]=(1-op.eps)*np.sum(vol*rate[j])
        # Independent telescoping mass check with molecular weights.
        mass_storage=op.eps*np.sum(vol*dc*mw[:,None,None])
        net_mass=np.sum(area*mw[:,None]*(flux[:,0]-flux[:,-1]))
        mass_defect[j]=mass_storage-net_mass
        h,_=op.thermo(t); from src.chemistry import RGAS
        dU=op.last_energy_terms['solid_and_gas_cv']*dt+op.eps*np.sum((h-RGAS*t[None,:,:])*dc,axis=0)
        ta,td,tr=op._temperature_faces(t,snap.face_velocity_m_s)
        ha,_=op.thermo(ta); hd,_=op.thermo(td)
        hf=np.sum(ha*adv+hd*dax,axis=0)
        wall[j]=np.sum(vol*op.last_energy_terms['wall_W_m3'])
        # zero conductive boundary flux at both ends in fixed-molar-flow mode
        energy_defect[j]=np.sum(vol*dU)-(np.sum(area*(hf[0]-hf[-1]))+wall[j])
    fin=op.flow.nominal_molar_flow_mol_s*op.flow.xin[0]
    history={'time_s':times,'T_max_K':T.max(axis=(1,2)),'T_mean_K':(T@weights).mean(axis=1),
             'T_outlet_area_mean_K':T[:,-1]@weights,'CO2_boundary_deficit':1-fout/fin,
             'CO2_reaction_rate_over_feed':reacted/fin,'CO2_inventory_mol':inventory,
             'CO2_outlet_mol_s':fout,'eta_min':eta.min(axis=(1,2)),'eta_max':eta.max(axis=(1,2)),
             'inlet_pressure_bar':pin/1e5,'wall_heat_into_bed_W':wall,
             'max_radial_pressure_deviation_relative':eos,'mass_balance_residual_kg_s':mass_defect,'energy_balance_residual_W':energy_defect}
    arrays={'time_s':times,'z_m':op.z,'r_m':op.r,'r_edges_m':op.r_edges,'T_K':T,'C_mol_m3':C,'eta':eta,'phi_R':phi,
            'rate_mol_m3cat_s':rate,'pressure_Pa':pressure,'velocity_faces_m_s':velocity,'axial_velocity_faces_m_s':uz,'radial_velocity_faces_m_s':ur,'local_pressure_Pa':plocal,'inlet_pressure_by_r_Pa':pin_r,**history}
    target=Path(cfg['output']['directory']); target.mkdir(parents=True,exist_ok=True)
    prefix=target/cfg['output']['basename']
    summary={'configuration':cfg,'nfev':sol.nfev,'njev':sol.njev,'nlu':sol.nlu,'seconds':perf_counter()-start,
             'T_max_final_K':float(T[-1].max()),'CO2_boundary_deficit_final':float(1-fout[-1]/fin),
             'min_concentration_mol_m3':float(C.min()),
             'max_radial_pressure_deviation_relative':float(eos.max()),
             'flow_closure':'local_eos_vector_ergun_2d',
             'integration_coordinates':'p_minus_pout, C_CO2, C_CH4, C_H2O, C_N2, T (H2 slot stores pressure)',
             'max_mass_balance_residual_kg_s':float(abs(mass_defect).max()),
             'max_energy_balance_residual_W':float(abs(energy_defect).max()),
             'note':'Approximate integral-Thiele closure, common local Deff scaled by the gas diffusivity ratio, no external film; Wall coefficient is wall-to-coolant; radial conduction is resolved. Local EOS with vector axial/radial quasi-steady Ergun; uniform inlet molar flux; no inertia, local mixture viscosity. Pressure deviation denotes actual radial variation, not EOS error. Transport coefficients need calibration. Transient boundary deficit includes storage.'}
    np.savez_compressed(str(prefix)+'.npz',species_order=np.asarray(model.species_order),**arrays)
    Path(str(prefix)+'.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    zz,rr=np.meshgrid(op.z,op.r,indexing='ij')
    final={'z_m':zz.ravel(),'r_m':rr.ravel(),'T_K':T[-1].ravel(),
           'eta':eta[-1].ravel(),'phi_R':phi[-1].ravel(),
           'rate_mol_m3cat_s':rate[-1].ravel(),
           'local_pressure_bar':plocal[-1].ravel(),
           'axial_velocity_cell_m_s':(.5*(uz[-1,:-1]+uz[-1,1:])).ravel(),
           'radial_velocity_cell_m_s':(.5*(ur[-1,:,:-1]+ur[-1,:,1:])).ravel()}
    for i,name in enumerate(model.species_order): final['C_'+name+'_mol_m3']=C[-1,i].ravel()
    axial={'z_m':op.z,'T_area_mean_K':T[-1]@weights,'T_axis_cell_K':T[-1,:,0],
           'T_wall_cell_K':T[-1,:,-1],'pressure_bar':pressure[-1]/1e5}
    write_numeric_workbook(str(prefix)+'.xlsx',{'History':history,'Final field':final,'Axial profiles':axial})
    if plots: plot_results(prefix,arrays,weights)
    print(f'2D {op.nz} x {op.nr}, Tmax={T[-1].max():.5f} K, nfev={sol.nfev}, {summary["seconds"]:.2f}s',flush=True)
    return arrays,summary



def plot_results(prefix,a,weights):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    z,r,t=a['z_m'],a['r_m'],a['time_s']
    for axis,field,label in [(ax[0,0],a['T_K'][-1]-273.15,'Final temperature (°C)'),
                             (ax[0,1],a['eta'][-1],'Final effectiveness factor')]:
        z_edges=np.linspace(0,z[-1]+(z[1]-z[0])/2,len(z)+1)
        mesh=axis.pcolormesh(z_edges,a['r_edges_m']*1000,field.T,shading='flat')
        fig.colorbar(mesh,ax=axis,label=label)
        axis.set(xlabel='z (m)',ylabel='r (mm)')
    ax[1,0].plot(t,a['T_max_K']-273.15,label='Maximum')
    ax[1,0].plot(t,a['T_outlet_area_mean_K']-273.15,label='Outlet area mean')
    ax[1,0].set(xlabel='Time (s)',ylabel='Temperature (°C)')
    ax[1,1].plot(t,a['CO2_boundary_deficit'],label='Boundary deficit')
    ax[1,1].plot(t,a['CO2_reaction_rate_over_feed'],label='Reaction / feed')
    ax[1,1].set(xlabel='Time (s)',ylabel='CO2 fraction')
    for axis in ax[1]: axis.legend();axis.grid(alpha=.25)
    fig.savefig(str(prefix)+'.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for k,label in [(0,'Axis cell'),(-1,'Wall cell')]:
        ax[0].plot(z,a['T_K'][-1,:,k]-273.15,label=label)
    ax[0].plot(z,a['T_K'][-1]@weights-273.15,label='Area mean')
    hot=int(np.argmax(a['T_K'][-1].max(axis=1)))
    for k in sorted(set([0,hot,len(z)-1])):
        ax[1].plot(r*1000,a['T_K'][-1,k]-273.15,label=f'z={z[k]:.4g} m')
    ax[0].set(xlabel='z (m)',ylabel='Final temperature (°C)')
    ax[1].set(xlabel='r (mm)',ylabel='Final temperature (°C)')
    for axis in ax: axis.legend();axis.grid(alpha=.25)
    fig.savefig(str(prefix)+'_profiles.png',dpi=150);plt.close(fig)

    if 'local_pressure_Pa' in a:
        fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for k,label in [(0,'Axis cell'),(-1,'Wall cell')]:
            ax[0].plot(z,a['local_pressure_Pa'][-1,:,k]/1e5,label=label)
        ax[0].set(xlabel='z (m)',ylabel='Final local pressure (bar)')
        ax[0].legend();ax[0].grid(alpha=.25)
        ax[1].plot(t,100*a['max_radial_pressure_deviation_relative'])
        ax[1].set(xlabel='Time (s)',ylabel='Max radial pressure deviation (%)')
        ax[1].grid(alpha=.25)
        fig.savefig(str(prefix)+'_pressure.png',dpi=150);plt.close(fig)
