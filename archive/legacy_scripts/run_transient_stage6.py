"""Stage 6 numerical verification: time tolerances, grid refinement, FV budgets.

Run: uv run python run_transient_stage6.py
Optional: --full for a somewhat finer and more expensive study.

NOTE: cross-grid comparisons are self-convergence evidence, not a
reference/experimental validation or a grid-independent solution.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import j0, jn_zeros
from src.models.reactor_2d.solvers.transient._enthalpy_rhs import EnthalpyErgunEOSSpatialRHS

from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._verification import audit_transient_result


def build_model(nz:int, nr:int, *, rtol:float=1e-6, atol:float=1e-8,
                max_step:float|None=None, t_end:float=0.05, nout:int=31):
    config=FullChemistry2DConfig.from_flat(
        solver_type='transient_mol', algorithm_mode='normal', Nz=nz, Nr=nr,
        radial_discretization='fvm', flow_model='ergun_eos', energy_model='enthalpy',
        reaction_enabled=True, t_start_s=0, t_end_s=t_end,
        n_time_outputs=nout, time_solver_method='BDF',
        time_solver_rtol=rtol, time_solver_atol=atol,
        time_solver_max_step_s=max_step,
    )
    params = MethanationReactorParams(Ftot0=0.2, T_cool=500.0, h_wall=350.0)
    model=FullChemistry2DReactorModel.from_reactor_params(params, 2.0, 0.025, config_2d=config)
    return model


def compare_fvm_fields(source, reference) -> dict[str,float]:
    """Compare a coarse result with another grid, sampling reference at coarse centers.

    Values refer to the *final physical time*, which must be the same.
    Interpolating finer fields to coarse-cell centers avoids extrapolation.
    """
    if not np.isclose(source.t_s[-1], reference.t_s[-1], rtol=0,atol=1e-12):
        raise ValueError('Reference results must use the same final physical time')
    if source.z_m.size > reference.z_m.size or source.r_m.size > reference.r_m.size:
        raise ValueError('Reference grid must be at least as fine as source grid')
    zz, rr = np.meshgrid(source.z_m,source.r_m,indexing='ij')
    xi=np.column_stack((zz.ravel(),rr.ravel()))
    def sampled(f):
        return RegularGridInterpolator((reference.z_m,reference.r_m),f,bounds_error=True)(xi).reshape(zz.shape)
    T_diff=source.temperature_K[-1]-sampled(reference.temperature_K[-1])
    co2_src=source.concentration_mol_m3['CO2'][-1]
    co2_diff=co2_src-sampled(reference.concentration_mol_m3['CO2'][-1])
    p_diff=source.axial_pressure_Pa[-1] - np.interp(source.z_m,reference.z_m,reference.axial_pressure_Pa[-1])
    return {
        'max_abs_temperature_K':float(np.max(np.abs(T_diff))),
        'l2_rms_temperature_K':float(np.sqrt(np.mean(T_diff**2))),
        'max_abs_CO2_mol_m3':float(np.max(np.abs(co2_diff))),
        'max_abs_pressure_bar':float(np.max(np.abs(p_diff))/1e5),
    }


def radial_operator_convergence():
    """Verify axisymmetric radial Laplacian against a Neumann Bessel eigenmode.

    J_0(alpha*r/R), alpha first root of J_1, has zero d/dr at r=0,R.
    Hence L_r f = -(alpha/R)^2*f. No reaction/flow; tests the
    *geometric operator* independently of time and stiff kinetics.
    """
    alpha=float(jn_zeros(1,1)[0])
    errors=[]
    for nr in (8,16,32,64):
        op=EnthalpyErgunEOSSpatialRHS(build_model(3,nr),reaction_enabled=False)
        R=op.r_edges[-1]
        f=j0(alpha*op.r/R)
        exact=-(alpha/R)**2*f
        numerical=op._radial_divergence(f,1.0)
        weights=op.radial_denominator
        rms=float(np.sqrt(np.sum((numerical-exact)**2*weights)/np.sum(weights)))
        ref=float(np.sqrt(np.sum(exact**2*weights)/np.sum(weights)))
        errors.append({'Nr':nr,'relative_rms':rms/ref})
    return errors


def run_study(*, full=False, output_path='results/transient_stage6_verification.json'):
    grids=[(5,3),(8,4),(12,6)] if not full else [(8,4),(12,6),(20,10)]
    tol_settings=[(2e-4,2e-6,0.02),(2e-5,2e-7,0.01),(2e-6,2e-8,0.005)]
    reference_grid=grids[1]
    spatial=[]
    for nz,nr in grids:
        print(f'[space] solving Nz={nz}, Nr={nr} ...', flush=True)
        model=build_model(nz,nr,rtol=2e-6,atol=2e-8,max_step=0.005)
        sol=model.solve()
        spatial.append((model,sol))
        print(f'  nfev={sol.nfev}, T_max_final={np.max(sol.temperature_K[-1]):.7f} K', flush=True)

    space_pairs=[]
    for (a,b) in zip(spatial,spatial[1:]):
        diff=compare_fvm_fields(a[1],b[1])
        space_pairs.append({'from_grid':[a[0].inputs.grid.Nz,a[0].inputs.grid.Nr],
                            'to_grid':[b[0].inputs.grid.Nz,b[0].inputs.grid.Nr], **diff})

    temporal=[]
    for rtol,atol,max_step in tol_settings:
        print(f'[time] solving Nz={reference_grid[0]}, Nr={reference_grid[1]}, '
              f'rtol={rtol:g}, atol={atol:g}, max_step_s={max_step:g} ...', flush=True)
        model=build_model(*reference_grid,rtol=rtol,atol=atol,max_step=max_step)
        sol=model.solve()
        temporal.append((model,sol))
        print(f'  nfev={sol.nfev}, T_max_final={np.max(sol.temperature_K[-1]):.7f} K',flush=True)

    time_pairs=[]
    for a,b in zip(temporal,temporal[1:]):
        delta=compare_fvm_fields(a[1],b[1])
        time_pairs.append({'from_rtol':a[0].inputs.grid.time_solver_rtol,
                           'to_rtol':b[0].inputs.grid.time_solver_rtol,**delta})

    print('[budget] auditing fine-grid solution (enthalpy + Ergun-EOS) ...',flush=True)
    finest_model, finest_sol=spatial[-1]
    budget=audit_transient_result(finest_model,finest_sol)
    audit={
        'species_balance_defect_mol':{name:float(v) for name,v in zip(budget.species_names,budget.species_balance_defect_mol)},
        'species_balance_relative':{name:float(v) for name,v in zip(budget.species_names,budget.species_balance_relative)},
        'energy_balance_defect_J':budget.energy_balance_defect_J,
        'energy_balance_relative':budget.energy_balance_relative,
        'max_instantaneous_species_rate_defect_mol_s':budget.max_instantaneous_species_rate_defect_mol_s,
        'max_instantaneous_energy_rate_defect_W':budget.max_instantaneous_energy_rate_defect_W,
    }
    radial_errors=radial_operator_convergence()
    summary={
        'radial_operator_eigenmode_test':radial_errors,
        'purpose':'Numerical self-convergence and FV budget verification; NOT experimental validation',
        'physics':'pseudo-homogeneous, Ergun/EOS, enthalpy, fixed effective transport properties',
        't_end_s':float(finest_sol.t_s[-1]),
        'spatial_comparisons':space_pairs,
        'time_comparisons':time_pairs,
        'budget':audit,
        'caveats':[
            'Spatial fields compared at coarse cell centers by linear interpolation; pairwise errors are not exact discretization errors.',
            'BDF uses adaptive internal steps; max_step_s is only an upper bound, not a fixed time step.',
            'Integrated budget defects include quadrature error from stored time samples.',
            'Verification does not validate Ergun closure, chemistry, or pseudo-homogeneous thermal equilibrium.',
        ],
    }
    output=Path(output_path)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nRadial operator analytic Neumann eigenmode check:')
    for p in radial_errors: print(f"  Nr={p['Nr']:>2d}: relative RMS={p['relative_rms']:.4e}")
    print('\nSelf-convergence differences:')
    for p in space_pairs:
        print('  Space',p['from_grid'],'->',p['to_grid'],':',
              f"max |dT|={p['max_abs_temperature_K']:.4e} K,",
              f"max |dCO2|={p['max_abs_CO2_mol_m3']:.4e} mol/m3")
    for p in time_pairs:
        print('  Time',p['from_rtol'],'->',p['to_rtol'],':',
              f"max |dT|={p['max_abs_temperature_K']:.4e} K,",
              f"max |dCO2|={p['max_abs_CO2_mol_m3']:.4e} mol/m3")
    print('Maximum species integrated relative defect:', f"{max(audit['species_balance_relative'].values()):.3e}")
    print('Integrated energy relative defect:',f"{audit['energy_balance_relative']:.3e}")
    print('Instantaneous species rate closure:', f"{audit['max_instantaneous_species_rate_defect_mol_s']:.3e} mol/s")
    print('Instantaneous energy rate closure:',f"{audit['max_instantaneous_energy_rate_defect_W']:.3e} W")
    print('Saved:',output)
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true',help='Use somewhat finer (slower) grid triplet')
    parser.add_argument('--output',default='results/transient_stage6_verification.json')
    args=parser.parse_args()
    run_study(full=args.full,output_path=args.output)
