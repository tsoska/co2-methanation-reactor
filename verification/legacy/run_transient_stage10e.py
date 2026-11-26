"""repeatable full-BDF profiling and optional pellet warm starts.

The global BDF solver receives a sparse Jacobian pattern.
This benchmark counts *actual* RHS calls (including finite-difference calls),
pellet evaluations, local nonlinear evaluations, and BDF linear solves.
Warm starts change only the initial iterate of each converged pellet solve.

    uv run python -m verification.legacy.run_transient_stage10e --grid 3 --full
    uv run python -m verification.legacy.run_transient_stage10e --grid 3 --film --full
    uv run python -m verification.legacy.run_transient_stage10e --grid 3 --audit-sparsity
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from verification.legacy.run_transient_stage10b import build
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_state import (
    pack_two_temperature, unpack_two_temperature,
)


def _make_operator(*, film: bool, grid: int, warm_start: bool):
    model = build(film=film,grid=grid,fast_jacobian=True,warm_start=warm_start)
    op = TwoTemperatureErgunEOSSpatialRHS(model)
    c, tg, ts = op.initial_two_temperature_fields()
    return model, op, pack_two_temperature(c,tg,ts)


def audit_sparsity(*, film: bool, grid: int, samples: int = 12) -> dict:
    """Spot-check that sampled true FD columns fit the declared global pattern.

    This catches *missing* dependencies, not overly conservative nonzeros.
    It is a numerical spot-check at the initial state, not a proof for every
    possible state (particularly around flow-direction or positivity switches).
    """
    _,op,y = _make_operator(film=film,grid=grid,warm_start=False)
    mask = op.jac_sparsity().tocsc()
    f0 = op(0.,y)
    columns = np.unique(np.linspace(0,y.size-1,min(samples,y.size),dtype=int))
    worst_missing = 0.
    worst_ratio = 0.
    worst_column = -1
    worst_row = -1
    for j in columns:
        h = 1e-5*max(abs(float(y[j])),1.)
        y1 = y.copy()
        y1[j] += h
        derivative = (op(0.,y1)-f0)/h
        rows = mask.indices[mask.indptr[j]:mask.indptr[j+1]]
        missing = np.ones(y.size,dtype=bool)
        missing[rows] = False
        error = float(np.max(np.abs(derivative[missing]))) if np.any(missing) else 0.
        ratio = error/max(float(np.max(np.abs(derivative))),1.)
        worst_missing = max(worst_missing,error)
        if ratio > worst_ratio:
            worst_ratio = ratio
            worst_column = int(j)
            worst_row = int(np.flatnonzero(missing)[np.argmax(np.abs(derivative[missing]))]) if np.any(missing) else -1
    if worst_ratio > 1e-5:
        raise AssertionError(f'Jacobian sparsity omitted detectable couplings: '
                             f'column={worst_column}, row={worst_row}, '
                             f'missing derivative={worst_missing:.3e}, relative error={worst_ratio:.3e}')
    return {
        'columns_checked':int(len(columns)),
        'state_size':int(y.size),
        'jac_sparsity_nonzeros':int(mask.nnz),
        'jac_sparsity_density':float(mask.nnz/(y.size*y.size)),
        'max_undeclared_derivative':worst_missing,
        'max_relative_undeclared_derivative':worst_ratio,
    }


def profile_bdf(*, film: bool, grid: int, warm_start: bool) -> dict:
    model,op,y0 = _make_operator(film=film,grid=grid,warm_start=warm_start)
    cfg = model.inputs.grid.transient_mol
    stats = {'rhs_calls_actual':0,'rhs_seconds':0.,
             'pellet_field_calls':0,'pellet_seconds':0.}
    original_evaluate = op.pellet_fvm.evaluate

    def timed_pellet(*args):
        start = perf_counter()
        try:
            return original_evaluate(*args)
        finally:
            stats['pellet_seconds'] += perf_counter()-start
            stats['pellet_field_calls'] += 1

    op.pellet_fvm.evaluate = timed_pellet

    def rhs(t,y):
        start = perf_counter()
        try:
            return op(t,y)
        finally:
            stats['rhs_seconds'] += perf_counter()-start
            stats['rhs_calls_actual'] += 1

    tic = perf_counter()
    sol = solve_ivp(
        rhs,(cfg.t_start_s,cfg.t_end_s),y0,
        method=cfg.time_solver_method,rtol=cfg.time_solver_rtol,
        atol=cfg.time_solver_atol,
        max_step=np.inf if cfg.time_solver_max_step_s is None else cfg.time_solver_max_step_s,
        jac_sparsity=op.jac_sparsity(),dense_output=True,
    )
    wall = perf_counter()-tic
    if not sol.success:
        raise RuntimeError('BDF failed: '+sol.message)
    cell_solves = op.pellet_fvm.total_cell_solves
    local_nfev = op.pellet_fvm.total_local_nfev
    warm_attempts = op.pellet_fvm.warm_attempts
    warm_fallbacks = op.pellet_fvm.warm_fallbacks
    c,tg,ts = unpack_two_temperature(sol.y[:,-1],op.ns,op.nz,op.nr)
    # Final chemistry evaluation is excluded from timing/counters above.
    p = op.flow.snapshot(c,tg).axial_pressure_Pa
    sources,_ = op.reaction_sources(c,ts,p)
    result = {
        'film':film,'reactor_grid':[grid,grid],
        'warm_start':warm_start,'wall_seconds':wall,
        'nfev_reported':int(sol.nfev),
        'njev':int(sol.njev),'nlu':int(sol.nlu),
        'rhs_calls_actual':stats['rhs_calls_actual'],
        'rhs_seconds':stats['rhs_seconds'],
        'pellet_field_calls':stats['pellet_field_calls'],
        'pellet_seconds':stats['pellet_seconds'],
        'pellet_cell_solves':cell_solves,
        'pellet_local_nfev':local_nfev,
        'warm_attempts':warm_attempts,'warm_fallbacks':warm_fallbacks,
        'Tg_max_K':float(tg.max()),'Ts_max_K':float(ts.max()),
        'rate_max_mol_m3cat_s':float(op.last_pellet_fvm_result.rate_mol_m3_catalyst_s.max()),
        'max_pellet_residual_mol_m3_s':float(op.last_pellet_fvm_result.max_species_balance_residual_mol_m3_s),
        'max_film_residual_mol_m2_s':float(op.last_pellet_fvm_result.max_film_balance_residual_mol_m2_s),
    }
    return result, (c,tg,ts,sol.y[:,-1].copy())


def compare(*, film: bool, grid: int, repeats: int = 1):
    cases = {}
    last_states = {}
    for warm in (False,True):
        runs = []
        for i in range(repeats):
            report,state = profile_bdf(film=film,grid=grid,warm_start=warm)
            runs.append(report)
            last_states[warm] = state
            print(f'grid={grid}x{grid} film={film} warm_start={warm} repeat={i+1}: '
                  f'wall={report["wall_seconds"]:.3f}s '
                  f'BDF_nfev={report["nfev_reported"]} '
                  f'actual_rhs={report["rhs_calls_actual"]} '
                  f'pellet_time={report["pellet_seconds"]:.3f}s '
                  f'local_nfev={report["pellet_local_nfev"]} '
                  f'warm_attempts={report["warm_attempts"]} '
                  f'fallbacks={report["warm_fallbacks"]}',flush=True)
        cases['warm' if warm else 'cold']={
            'median_wall_seconds':float(median(run['wall_seconds'] for run in runs)),
            'runs':runs,
        }
    cold,hot = last_states[False],last_states[True]
    verification={
        'max_abs_concentration_difference_mol_m3':float(np.max(np.abs(cold[0]-hot[0]))),
        'max_abs_Tg_difference_K':float(np.max(np.abs(cold[1]-hot[1]))),
        'max_abs_Ts_difference_K':float(np.max(np.abs(cold[2]-hot[2]))),
        'max_abs_state_difference':float(np.max(np.abs(cold[3]-hot[3]))),
    }
    if not np.allclose(cold[3],hot[3],rtol=1e-8,atol=1e-7):
        raise AssertionError('Warm and cold global BDF solutions differ beyond verification tolerance')
    cases['speedup'] = cases['cold']['median_wall_seconds']/cases['warm']['median_wall_seconds']
    cases['verification']=verification
    print(f'Full BDF warm-start speedup: {cases["speedup"]:.2f} x; '
          f'max |Tg diff|={verification["max_abs_Tg_difference_K"]:.3e} K; '
          f'max |Ts diff|={verification["max_abs_Ts_difference_K"]:.3e} K',flush=True)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--film',action='store_true')
    parser.add_argument('--grid',type=int,default=2,help='Square reactor grid: 2 to 5')
    parser.add_argument('--full',action='store_true',help='Compatibility with Stage 10D; BDF always runs')
    parser.add_argument('--repeats',type=int,default=1,help='Number of repeated runs per option')
    parser.add_argument('--audit-sparsity',action='store_true',help='Numerical spot-check of global sparsity')
    args = parser.parse_args()
    if args.grid<2 or args.grid>5 or args.repeats<1:
        parser.error('Require 2 <= --grid <= 5 and --repeats >= 1')
    audit = audit_sparsity(film=args.film,grid=args.grid) if args.audit_sparsity else None
    if audit is not None:
        print('Global BDF sparsity audit:',audit,flush=True)
    result = compare(film=args.film,grid=args.grid,repeats=args.repeats)
    result['sparsity_audit']=audit
    result['limitations'] = ('Warm starts reuse iterates, not rates; quasi-steady isothermal pellets, '
        'common effective diffusivity and simplified Stefan remain unvalidated. '
        'Short physical-time runs are performance tests, not grid/experimental validation.')
    path = Path('results')/f'stage10e_profile_{"film" if args.film else "nofilm"}_{args.grid}x{args.grid}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print('Saved:',path,flush=True)


if __name__ == '__main__':
    main()
