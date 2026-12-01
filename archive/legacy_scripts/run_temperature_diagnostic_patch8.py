"""Temperature diagnostics for Stage/Patch 8. No source-code modifications required.

Four controlled comparisons:
  A: closed adiabatic reacting bed (flow/transport disabled ONLY in this test)
  B: reacting bed, prescribed/frozen initial face velocities
  C: reacting bed, dynamic EOS/Ergun face velocities
  D: adiabatic nonreacting bed, dynamic EOS/Ergun velocities

The code runs a standalone scipy BDF integration using the existing Stage 8
TwoTemperatureErgunEOSSpatialRHS. These are NUMERICAL/PHYSICS DIAGNOSTICS,
not experimental validation. Results written to results/temperature_diagnostic_patch8.json.
Run from reactor repository root: uv run python run_temperature_diagnostic_patch8.py
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_ivp
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_state import pack_two_temperature, unpack_two_temperature

DURATION_S = 0.05


def model_for(*, reaction_enabled: bool, wall_h: float) -> FullChemistry2DReactorModel:
    cfg = FullChemistry2DConfig.from_flat(
        solver_type='transient_mol', algorithm_mode='normal',
        Nz=8, Nr=4, radial_discretization='fvm',
        flow_model='ergun_eos', energy_model='two_temperature',
        reaction_enabled=reaction_enabled,
        mass_transfer_model='none',  # deliberately disable Stage-8 film to isolate heat model
        gas_solid_heat_transfer_W_m3_K=1.0e5,
        initial_solid_temperature_K=550.0,
        t_start_s=0.0, t_end_s=DURATION_S, n_time_outputs=11,
        time_solver_method='BDF', time_solver_rtol=2e-6,
        time_solver_atol=2e-8, time_solver_max_step_s=0.005,
    )
    p = MethanationReactorParams(Ftot0=0.2, T_cool=500.0, h_wall=wall_h)
    return FullChemistry2DReactorModel.from_reactor_params(
        p, 2.0, 0.025, config_2d=cfg)


def examine(label: str, *, reaction_enabled: bool, wall_h: float,
            velocity_mode: str):
    model = model_for(reaction_enabled=reaction_enabled, wall_h=wall_h)
    op = TwoTemperatureErgunEOSSpatialRHS(model, reaction_enabled=reaction_enabled)
    c0, tg0, ts0 = op.initial_two_temperature_fields()
    normal_snapshot = op.flow.snapshot

    if velocity_mode == 'zero':
        # Clean test of where chemical heat enters: remove *all* spatial
        # transport, wall cooling and convection. Keep EOS pressure for rates.
        def no_flow(c, tg):
            s = normal_snapshot(c, tg)
            return replace(s, face_velocity_m_s=np.zeros_like(s.face_velocity_m_s))
        op.flow.snapshot = no_flow
        op.dax = op.dr_species = 0.0
        op.lax = op.lr = op.wall_h_eff = 0.0
    elif velocity_mode == 'fixed':
        # Prescribe the INITIAL Ergun face velocities and keep them in time.
        fixed_faces = normal_snapshot(c0, tg0).face_velocity_m_s.copy()
        def fixed_flow(c, tg):
            s = normal_snapshot(c, tg)
            return replace(s, face_velocity_m_s=fixed_faces)
        op.flow.snapshot = fixed_flow
    elif velocity_mode != 'ergun_eos':
        raise ValueError(velocity_mode)

    y0 = pack_two_temperature(c0, tg0, ts0)
    init_dc, init_dtg, init_dts = op.terms_two_temperature(c0, tg0, ts0)
    init_exchange = op.last_exchange_W_m3.copy()
    init_solid_rxn_heat = op.last_reaction_solid_heat_W_m3.copy()
    sol = solve_ivp(op, (0.0, DURATION_S), y0, method='BDF',
                    rtol=2e-6, atol=2e-8, max_step=0.005,
                    jac_sparsity=op.jac_sparsity(), t_eval=np.linspace(0, DURATION_S, 11))
    if not sol.success:
        raise RuntimeError(f'{label}: {sol.message}')

    c, tg, ts = unpack_two_temperature(sol.y[:, -1], op.ns, op.nz, op.nr)
    op.terms_two_temperature(c, tg, ts)
    gap = ts-tg
    imax = np.unravel_index(np.argmax(tg), tg.shape)
    result = dict(
        label=label,
        velocity_mode=velocity_mode,
        reaction_enabled=reaction_enabled,
        wall_heat_transfer_W_m2_K=wall_h,
        nfev=int(sol.nfev),
        initial_max_dTg_dt_K_s=float(np.max(init_dtg)),
        initial_min_dTg_dt_K_s=float(np.min(init_dtg)),
        initial_max_dTs_dt_K_s=float(np.max(init_dts)),
        initial_min_dTs_dt_K_s=float(np.min(init_dts)),
        initial_solid_rxn_heat_max_W_m3=float(np.max(init_solid_rxn_heat)),
        initial_gas_solid_exchange_max_abs_W_m3=float(np.max(np.abs(init_exchange))),
        final_max_Tg_K=float(np.max(tg)),
        final_max_Ts_K=float(np.max(ts)),
        final_min_Ts_minus_Tg_K=float(np.min(gap)),
        final_max_Ts_minus_Tg_K=float(np.max(gap)),
        final_mean_Ts_minus_Tg_K=float(np.mean(gap)),
        final_Tg_at_Tg_peak_K=float(tg[imax]),
        final_Ts_at_Tg_peak_K=float(ts[imax]),
        final_Tg_peak_cell_z_r=[int(imax[0]), int(imax[1])],
        final_all_cells_Ts_above_Tg=bool(np.all(gap>0)),
        final_all_cells_Tg_above_Ts=bool(np.all(gap<0)),
        final_max_abs_Ts_minus_Tg_K=float(np.max(np.abs(gap))),
        final_pressure_outlet_bar=float(op.last_flow_snapshot.axial_pressure_Pa[-1]/1e5),
    )
    print(f'\n[{label}]  nfev={sol.nfev}', flush=True)
    print(f'  initial dTg/dt [min,max]: {result["initial_min_dTg_dt_K_s"]:.6g}, {result["initial_max_dTg_dt_K_s"]:.6g} K/s')
    print(f'  initial dTs/dt [min,max]: {result["initial_min_dTs_dt_K_s"]:.6g}, {result["initial_max_dTs_dt_K_s"]:.6g} K/s')
    print(f'  initial solid reaction heating max: {result["initial_solid_rxn_heat_max_W_m3"]:.6g} W/m3 bed')
    print(f'  final Tg_max={result["final_max_Tg_K"]:.9f} K, Ts_max={result["final_max_Ts_K"]:.9f} K')
    print(f'  final Ts-Tg [min,max]: {result["final_min_Ts_minus_Tg_K"]:.6f}, {result["final_max_Ts_minus_Tg_K"]:.6f} K')
    return result


def main():
    print('Patch 8 standalone temperature checks (film disabled, t_end=0.05 s)')
    records = [
        examine('A_closed_reacting_adiabatic', reaction_enabled=True, wall_h=0.0, velocity_mode='zero'),
        examine('B_reacting_fixed_velocity', reaction_enabled=True, wall_h=350.0, velocity_mode='fixed'),
        examine('C_reacting_ergun_eos', reaction_enabled=True, wall_h=350.0, velocity_mode='ergun_eos'),
        examine('D_nonreacting_adiabatic_ergun_eos', reaction_enabled=False, wall_h=0.0, velocity_mode='ergun_eos'),
    ]
    rA,rB,rC,rD=records
    print('\n--- INTERPRETATION ---')
    print('A verifies first heating is in solid, with no flow or wall effects.')
    if rA['final_min_Ts_minus_Tg_K'] > 0:
        print('A CHECK: PASS (solid warmer than gas everywhere at end).')
    else:
        print('A CHECK: INVESTIGATE (solid NOT warmer everywhere).')
    print(f'B vs C: min(Ts-Tg)={rB["final_min_Ts_minus_Tg_K"]:.6f} vs {rC["final_min_Ts_minus_Tg_K"]:.6f} K')
    print(f'D no-reaction gas warmup = {rD["final_max_Tg_K"]-550.0:+.9f} K (diagnostic, not automatically a bug).')
    out=Path('results/temperature_diagnostic_patch8.json')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved:',out)


if __name__=='__main__':
    main()
