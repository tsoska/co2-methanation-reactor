"""Single-case transient workflow and reproducible outputs.

No governing-equation edits: uses the same reactor builder, BDF method,
chemistry, and nonlinear pellet closure as the historical verification runs.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.workflows.reactor_factory import build_reactor, options_from_config
from src.models.reactor_2d.solvers.transient.grid_error_metrics import endpoint_reactor_metrics


def _run(**options):
    model = build_reactor(**options)
    before = perf_counter()
    result = model.solve()
    return model, result, perf_counter() - before


def _finite_positive(value, name, *, limit=None):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f'{name} must be positive and numeric')
    if not np.isfinite(value) or value <= 0 or (limit is not None and value >= limit):
        raise ValueError(f'{name} must be finite, >0' + (f', <{limit}' if limit else ''))
    return float(value)


# The original historical baseline values.  Older saved simulation JSONs and
# the tiny smoke config remain readable; the validated config is normalised
# with these defaults *before* model construction and saved metadata creation.
PHYSICAL_DEFAULTS = {
    'reactor': {
        'length_m': 2.0, 'diameter_m': 0.025,
        'bed_porosity': 0.42, 'particle_diameter_m': 0.002,
    },
    'feed': {
        'pressure_bar': 20.0, 'temperature_K': 550.0,
        'total_molar_flow_mol_s': 0.2,
        'mole_fractions': {'CO2': 0.20, 'H2': 0.78, 'CH4': 0.0, 'H2O': 0.0, 'N2': 0.02},
    },
    'cooling': {'temperature_K': 500.0, 'wall_heat_transfer_W_m2_K': 350.0},
    'pellet': {'effective_diffusivity_m2_s': 1e-7,
               'gas_solid_mass_transfer_m_s': 0.002},
    'thermal': {'initial_solid_temperature_K': 550.0,
                'gas_solid_heat_transfer_W_m3_K': 1e5},
    'kinetics': {
        'catalyst_density_kg_m3': 1244.0,
        'k0_mol_per_m3_s_atm_order': 18000.0,
        'activation_energy_J_mol': 70000.0,
        'reaction_order': 0.15, 'reversible': True,
    },
}


def _nonnegative(value, name, *, positive=False):
    if not isinstance(value, (int,float)) or isinstance(value, bool) or not np.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if value < 0 or (positive and value == 0):
        raise ValueError(f'{name} must be '+('positive' if positive else 'nonnegative'))
    return float(value)


def read_config(path):
    """Read/validate JSON, including physical parameters and legacy defaults."""
    import copy
    config = (copy.deepcopy(path) if isinstance(path, dict)
              else json.loads(Path(path).read_text(encoding='utf-8')))
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a JSON object')
    required = {
        'reactor': {'Nz', 'Nr', 'radial_stretch_power'},
        'pellet': {'shells', 'film_mass_transfer'},
        'boundary': {'inlet_flow_mode', 'outlet_pressure_bar'},
        'time': {'t_end_s', 'outputs', 'rtol', 'atol', 'max_step_s'},
        'output': {'directory', 'basename'},
    }
    allowed = set(required) | set(PHYSICAL_DEFAULTS)
    unknown_sections = set(config)-allowed
    if unknown_sections:
        raise ValueError(f'Unknown configuration sections: {sorted(unknown_sections)}')
    for name, keys in required.items():
        if name not in config or not isinstance(config[name],dict):
            raise ValueError(f'Missing/invalid configuration section: {name}')
        missing=keys-set(config[name])
        if missing:
            raise ValueError(f'Configuration {name}: missing keys {sorted(missing)}')
    for name, defaults in PHYSICAL_DEFAULTS.items():
        if name not in config:
            config[name] = copy.deepcopy(defaults)
        else:
            if not isinstance(config[name],dict):
                raise ValueError(f'{name} must be a JSON object')
            for k, value in defaults.items():
                if k not in config[name]:
                    config[name][k] = copy.deepcopy(value)
    for name, vals in config.items():
        allowed_keys=required.get(name,set())|set(PHYSICAL_DEFAULTS.get(name,{}))
        unknown=set(vals)-allowed_keys
        if unknown:
            raise ValueError(f'Unknown {name} parameters: {sorted(unknown)}')
    grid=config['reactor']
    for field in ('Nz','Nr'):
        n=grid[field]
        if type(n) is not int or not 2 <= n <= 64:
            raise ValueError(f'{field} must be an integer from 2 to 64')
    stretch=_finite_positive(grid['radial_stretch_power'],'radial_stretch_power')
    if not 1 <= stretch <= 4:
        raise ValueError('radial_stretch_power must be within [1,4]')
    for field in ('length_m','diameter_m','particle_diameter_m'):
        _finite_positive(grid[field],f'reactor.{field}')
    eps = _finite_positive(grid['bed_porosity'],'reactor.bed_porosity',limit=1)
    if grid['particle_diameter_m'] >= grid['diameter_m']:
        raise ValueError('reactor.particle_diameter_m must be smaller than diameter_m')
    feed=config['feed']
    _finite_positive(feed['pressure_bar'],'feed.pressure_bar')
    _finite_positive(feed['temperature_K'],'feed.temperature_K')
    _finite_positive(feed['total_molar_flow_mol_s'],'feed.total_molar_flow_mol_s')
    fractions=feed['mole_fractions']
    if not isinstance(fractions,dict) or set(fractions) != {'CO2','H2','CH4','H2O','N2'}:
        raise ValueError('feed.mole_fractions must list exactly CO2, H2, CH4, H2O, N2')
    for species, val in fractions.items():
        _nonnegative(val,f'feed.mole_fractions.{species}')
    if not np.isclose(sum(fractions.values()),1.0,rtol=0,atol=1e-8):
        raise ValueError('feed.mole_fractions must sum to 1.0')
    if fractions['CO2'] <= 0:
        raise ValueError('feed.mole_fractions.CO2 must be positive for CO2 report')
    cool=config['cooling']
    _finite_positive(cool['temperature_K'],'cooling.temperature_K')
    _nonnegative(cool['wall_heat_transfer_W_m2_K'],'cooling.wall_heat_transfer_W_m2_K')
    pel=config['pellet']
    if type(pel['shells']) is not int or not 2 <= pel['shells'] <= 40:
        raise ValueError('pellet.shells must be an integer from 2 to 40')
    if type(pel['film_mass_transfer']) is not bool:
        raise ValueError('film_mass_transfer must be a boolean')
    _finite_positive(pel['effective_diffusivity_m2_s'],'pellet.effective_diffusivity_m2_s')
    _finite_positive(pel['gas_solid_mass_transfer_m_s'],'pellet.gas_solid_mass_transfer_m_s')
    thermal=config['thermal']
    _finite_positive(thermal['initial_solid_temperature_K'],'thermal.initial_solid_temperature_K')
    _nonnegative(thermal['gas_solid_heat_transfer_W_m3_K'],'thermal.gas_solid_heat_transfer_W_m3_K')
    kin=config['kinetics']
    _finite_positive(kin['catalyst_density_kg_m3'],'kinetics.catalyst_density_kg_m3')
    _finite_positive(kin['k0_mol_per_m3_s_atm_order'],'kinetics.k0_mol_per_m3_s_atm_order')
    _nonnegative(kin['activation_energy_J_mol'],'kinetics.activation_energy_J_mol')
    _finite_positive(kin['reaction_order'],'kinetics.reaction_order')
    if type(kin['reversible']) is not bool:
        raise ValueError('kinetics.reversible must be boolean')
    bc=config['boundary']
    if bc['inlet_flow_mode'] not in ('fixed_molar_flow','fixed_pressure'):
        raise ValueError('Unrecognized inlet flow mode')
    if bc['outlet_pressure_bar'] is not None:
        _finite_positive(bc['outlet_pressure_bar'],'outlet_pressure_bar')
        if bc['outlet_pressure_bar'] >= feed['pressure_bar']:
            raise ValueError('outlet_pressure_bar must be below nominal feed.pressure_bar')
    tm=config['time']
    _finite_positive(tm['t_end_s'],'t_end_s')
    if type(tm['outputs']) is not int or tm['outputs'] < 2:
        raise ValueError('outputs must be an integer >=2')
    _finite_positive(tm['rtol'],'rtol',limit=1)
    _finite_positive(tm['atol'],'atol')
    if tm['max_step_s'] is not None:
        _finite_positive(tm['max_step_s'],'max_step_s')
    out=config['output']
    if not isinstance(out['directory'],str) or not out['directory'].strip():
        raise ValueError('output.directory must be a non-empty string')
    if (not isinstance(out['basename'],str) or not out['basename'].strip()
            or not out['basename'].replace('_','').replace('-','').isalnum()):
        raise ValueError('output.basename may contain letters, digits, underscores and hyphens')
    return config


def _traces(model, result):
    """Exact annular volume measures for nonuniform, axisymmetric FV grids."""
    times = np.asarray(result.t_s, dtype=float)
    tg = np.asarray(result.temperature_K, dtype=float)
    ts = np.asarray(result.solid_temperature_K, dtype=float)
    nt, nz, nr = ts.shape
    edges = np.asarray(model.radial_grid.edges, dtype=float)
    L = float(model.inputs.geometry.length_m)
    # Full (z,r) FV cell-volume weights: the denominator must cover all Nz layers.
    annulus_volumes = np.diff(edges**2)[None, :] * (L/nz) * np.pi
    weights = np.broadcast_to(annulus_volumes, (nz, nr))
    eps = float(model.inputs.geometry.bed_porosity)
    solid_ids = np.argmax(ts.reshape(nt,-1),axis=1)
    gas_ids = np.argmax(tg.reshape(nt,-1),axis=1)
    sz,sr=np.divmod(solid_ids,nr)
    gz,gr=np.divmod(gas_ids,nr)
    co2=np.asarray(result.concentration_mol_m3['CO2'],dtype=float)
    return {
        'time_s': times,
        'Tg_max_K': np.max(tg,axis=(1,2)),
        'Ts_max_K': np.max(ts,axis=(1,2)),
        'Tg_mean_K': np.sum(tg*weights,axis=(1,2)) / np.sum(weights),
        'Ts_mean_K': np.sum(ts*weights,axis=(1,2)) / np.sum(weights),
        'dTs_max_dt_K_s': np.gradient(np.max(ts,axis=(1,2)),times),
        'CO2_inventory_mol': eps*np.sum(co2*weights,axis=(1,2)),
        'hotspot_Ts_z_m': np.asarray(result.z_m)[sz],
        'hotspot_Ts_r_m': np.asarray(result.r_m)[sr],
        'hotspot_Tg_z_m': np.asarray(result.z_m)[gz],
        'hotspot_Tg_r_m': np.asarray(result.r_m)[gr],
    }


def _plots(prefix, model, result, traces):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    times=traces['time_s']
    fig,ax=plt.subplots(2,1,figsize=(9,7),constrained_layout=True)
    ax[0].plot(times,traces['Ts_max_K']-273.15,label='Solid max')
    ax[0].plot(times,traces['Tg_max_K']-273.15,label='Gas max')
    ax[0].plot(times,traces['Ts_mean_K']-273.15,ls='--',label='Solid volume mean')
    ax[0].set(ylabel='Temperature (°C)',title='Transient reactor temperature')
    ax[0].legend()
    ax[1].plot(times,traces['CO2_inventory_mol'],label='CO2 inventory')
    ax[1].set(xlabel='Physical time (s)',ylabel='CO2 inventory (mol)',title='Transient CO2 storage')
    for axis in ax:axis.grid(alpha=.25)
    fig.savefig(str(prefix)+'_history.png',dpi=150)
    plt.close(fig)

    zedges=np.linspace(0,float(model.inputs.geometry.length_m),
                       result.solid_temperature_K.shape[1]+1)
    redges=np.asarray(model.radial_grid.edges,dtype=float)
    fig,ax=plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
    for axis,values,title in zip(ax,[result.solid_temperature_K[-1],result.temperature_K[-1]],
                                 ['Solid temperature (°C)','Gas temperature (°C)']):
        m=axis.pcolormesh(zedges,redges,values.T-273.15,shading='flat')
        axis.set(ylabel='Radius r (m)',title=title)
        fig.colorbar(m,ax=axis,label='°C')
    ax[-1].set(xlabel='Axial position z (m)')
    fig.savefig(str(prefix)+'_final_temperatures.png',dpi=150)
    plt.close(fig)


def run_simulation(config, *, with_plots=True, make_report=True, kinetic_samples=9):
    """Run one independent model instance; does not alter any model physics."""
    # Validate both filename and dictionary callers using the same rules.
    cfg = read_config(config)
    grid=cfg['reactor']; pel=cfg['pellet']; time=cfg['time']; bc=cfg['boundary']
    print(f'Reactor: {grid["Nz"]}x{grid["Nr"]}, pellet shells={pel["shells"]}, '
          f'film={pel["film_mass_transfer"]}, t_end={time["t_end_s"]} s',flush=True)
    model,result,elapsed=_run(**options_from_config(cfg))
    endpoint=endpoint_reactor_metrics(model,result)
    traces=_traces(model,result)
    target=Path(cfg['output']['directory']);target.mkdir(exist_ok=True,parents=True)
    prefix=target/cfg['output']['basename']
    summary={
      'model':'transient_2d_heterogeneous_co2_methanation',
      'configuration':cfg,
      'solver':{'method':'BDF','nfev':int(result.nfev),'wall_seconds':float(elapsed)},
      'endpoint':endpoint,
      'trace_keys':list(traces),
      'notes':[
        'Temperature fields are gas/solid continuum fields; pellets use a quasi-steady spherical FVM closure.',
        'Pressure/velocity use algebraic Ergun/EOS, not fully-resolved Navier–Stokes.',
        'Boundary CO2 deficit at transient times includes accumulation; it is not reaction extent.',
        'Exact FV conservation is numerical verification, not experimental validation.',
        'Baseline geometry, feed, cooling, gas-solid transport and kinetic constants come from the saved configuration.',
        'Other constitutive closures still use documented model defaults.',
      ],
    }
    (Path(str(prefix)+'.json')).write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    arrays={**traces,
        'z_m':result.z_m,'r_m':result.r_m,'r_edges_m':model.radial_grid.edges,
        'Tg_history_K':result.temperature_K, 'Ts_history_K':result.solid_temperature_K}
    for species in model.species_order:
        arrays[f'C_{species}_history_mol_m3']=result.concentration_mol_m3[species]
    np.savez_compressed(str(prefix)+'.npz',**arrays)
    # Export true numeric Excel cells; CSV may use '.' regardless of Greek locale.
    from src.postprocessing.excel_export import write_numeric_workbook, archive_old_csv_files
    xlsx_path = write_numeric_workbook(str(prefix)+'_history.xlsx',
                                       {'Simulation History': traces})
    # Previous versions also emitted a CSV duplicate of the same time history.
    # Keep any existing file, but out of the active results folder.
    archive_old_csv_files(target, [prefix.name + '_history.csv'])
    if with_plots:
        _plots(prefix,model,result,traces)
    print(f'Completed: nfev={result.nfev}, wall={elapsed:.2f}s, '
          f'Ts_max={endpoint["Ts_max_K"]:.3f} K, '
          f'CO2 boundary deficit={endpoint["CO2_fvm_boundary_deficit"]:.5f}',flush=True)
    print('Saved:',str(prefix)+'.json',str(prefix)+'.npz',
          str(xlsx_path),flush=True)
    if make_report:
        # Postprocessing never modifies the numerical solver or its saved solution.
        from src.postprocessing.transient_report import create_report
        create_report(str(prefix)+'.npz',output_dir=target/'report',plots=with_plots,
                      kinetic_samples=kinetic_samples)
    return summary
