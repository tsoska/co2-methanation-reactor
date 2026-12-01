"""Axisymmetric axial/radial FV states, shared gas/solid T, integral-Thiele catalyst closure."""
from pathlib import Path
from time import perf_counter
import numpy as np
from src.pseudohomogeneous.integration import integrate_2d
from src.pseudohomogeneous.diagnostics import diagnostics_2d
from src.pseudohomogeneous.outputs import write_outputs
from src.pseudohomogeneous.plots import plot_2d as plot_results


from src.workflows.pseudohomogeneous_common import (
    IntegralThieleRHS, build_common, load_input, output_times, validate_common,
    validate_initial_composition,
)


def read_config(source):
    cfg = load_input(source)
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
    cfg.pop('model')
    cfg = validate_common(cfg)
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


class PseudoHomogeneous2DRHS(LocalTransportMixin, IntegralThieleRHS):
    def __init__(self,model,rate_function=None,initial_mole_fractions=None):
        if model.inputs.grid.Nr < 2:
            raise ValueError('2D requires Nr >= 2')
        super().__init__(model, rate_function, initial_mole_fractions)
        self.flow = LocalPressureFlow(model,self)


def build(config):
    cfg=read_config(config)
    cfg, model, operator = build_common(cfg, PseudoHomogeneous2DRHS)
    return cfg, model, operator


def run(config,plots=True,output_dir=None,coolant_K=None):
    config = read_config(config)
    if output_dir is not None: config['output']['directory'] = str(output_dir)
    if coolant_K is not None: config['cooling']['temperature_K'] = float(coolant_K)
    cfg,model,op=build(config)
    tm=cfg['time']
    times=output_times(tm)
    c0,t0=op.initial_fields()
    sol, C, T, start = integrate_2d(op, tm, times, c0, t0)
    arrays, sheets = diagnostics_2d(model, op, times, C, T)
    target=Path(cfg['output']['directory']); target.mkdir(parents=True,exist_ok=True)
    prefix=target/cfg['output']['basename']
    summary={'configuration':cfg,'nfev':sol.nfev,'njev':sol.njev,'nlu':sol.nlu,'seconds':perf_counter()-start,
             'T_max_final_K':float(T[-1].max()),'CO2_boundary_deficit_final':float(arrays['CO2_boundary_deficit'][-1]),
             'min_concentration_mol_m3':float(C.min()),
             'max_radial_pressure_deviation_relative':float(arrays['max_radial_pressure_deviation_relative'].max()),
             'flow_closure':'local_eos_vector_ergun_2d',
             'integration_coordinates':'p_minus_pout, C_CO2, C_CH4, C_H2O, C_N2, T (H2 slot stores pressure)',
             'max_mass_balance_residual_kg_s':float(abs(arrays['mass_balance_residual_kg_s']).max()),
             'max_energy_balance_residual_W':float(abs(arrays['energy_balance_residual_W']).max()),
             'note':'Approximate integral-Thiele closure, common local Deff scaled by the gas diffusivity ratio, no external film; Wall coefficient is wall-to-coolant; radial conduction is resolved. Local EOS with vector axial/radial quasi-steady Ergun; uniform inlet molar flux; no inertia, local mixture viscosity. Pressure deviation denotes actual radial variation, not EOS error. Transport coefficients need calibration. Transient boundary deficit includes storage.'}
    write_outputs(prefix, model.species_order, arrays, summary, sheets)
    if plots:
        area = np.pi * op.radial_denominator
        plot_results(prefix, arrays, area / area.sum())
    print(f'2D {op.nz} x {op.nr}, Tmax={T[-1].max():.5f} K, nfev={sol.nfev}, {summary["seconds"]:.2f}s',flush=True)
    return arrays,summary
