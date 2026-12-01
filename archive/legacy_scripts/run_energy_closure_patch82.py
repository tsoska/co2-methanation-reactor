"""Patch 8.2: experimental comparisons of competing idealized gas/solid closures.

No model here is experimental validation.  The EOS pressure derivative is
computed directly from gas mole and temperature derivatives and checked
against the enthalpy/internal-energy storage identity.

Run: uv run python run_energy_closure_patch82.py
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import replace
from archive.legacy_scripts.run_energy_split_patch81 import make_model
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_state import pack_two_temperature,unpack_two_temperature
from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot


def solve_one(split: str, *, closed=False):
    model=make_model(split,reacting=True,h_wall=0. if closed else 350.)
    op=TwoTemperatureErgunEOSSpatialRHS(model,reaction_enabled=True)
    c0,tg0,ts0=op.initial_two_temperature_fields()
    if closed:
        original=op.flow.snapshot
        op.flow.snapshot=lambda c,t: replace(original(c,t),face_velocity_m_s=np.zeros(op.nz+1))
        op.dax=op.dr_species=op.lax=op.lr=op.wall_h_eff=0.
    y0=pack_two_temperature(c0,tg0,ts0)
    sol=solve_ivp(op,(0.,0.05),y0,method='BDF',rtol=2e-6,atol=2e-8,
                  max_step=0.005,jac_sparsity=op.jac_sparsity())
    if not sol.success: raise RuntimeError(sol.message)
    c,tg,ts=unpack_two_temperature(sol.y[:,-1],op.ns,op.nz,op.nr)
    budget=audit_two_temperature_snapshot(op,c,tg,ts)
    rec={'split':split,'closed':closed,'nfev':int(sol.nfev),
         'final_Tg_max_K':float(tg.max()),'final_Ts_max_K':float(ts.max()),
         'final_Ts_minus_Tg_min_K':float(np.min(ts-tg)),
         'final_Ts_minus_Tg_max_K':float(np.max(ts-tg)),
         'pressure_storage_rate_max_abs_Pa_s':float(np.max(np.abs(op.last_gas_pressure_rate_Pa_s))),
         'enthalpy_minus_pressure_minus_internal_max_W_m3':float(np.max(np.abs(op.last_pressure_identity_residual_W_m3))),
         'energy_rate_residual_W':float(abs(budget.total_energy_balance_rate_error_W)),
         'species_rate_residual_mol_s':float(np.max(np.abs(budget.species_balance_rate_error_mol_s)))}
    print(f'[{split:14s} {"closed" if closed else "flow":6s}] '
          f'nfev={rec["nfev"]}; Tg_max={rec["final_Tg_max_K"]:.8f} K; '
          f'Ts_max={rec["final_Ts_max_K"]:.8f} K; '
          f'min(Ts-Tg)={rec["final_Ts_minus_Tg_min_K"]:+.7f} K; '
          f'pressure identity={rec["enthalpy_minus_pressure_minus_internal_max_W_m3"]:.3e} W/m3; '
          f'energy closure={rec["energy_rate_residual_W"]:.3e} W',flush=True)
    return rec,{'C':c,'Tg':tg,'Ts':ts}


def main():
    print('Patch 8.2: donor-side enthalpy vs surface enthalpy vs legacy; film OFF; t_end=0.05s')
    records={};fields={}
    for mode,closed in [('internal',False),('enthalpy',False),('donor_enthalpy',False),
                        ('enthalpy',True),('donor_enthalpy',True)]:
        key=f'{mode}_{"closed" if closed else "flow"}'
        records[key],fields[key]=solve_one(mode,closed=closed)
    target=Path('results');target.mkdir(exist_ok=True)
    (target/'patch82_energy_closure_comparison.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    np.savez_compressed(target/'patch82_energy_closure_comparison.npz',
       **{f'{key}_{name}':v for key,fields_case in fields.items() for name,v in fields_case.items()})
    print('Saved:',target/'patch82_energy_closure_comparison.json')
    print('CAUTION: this tests model-form alternatives and the EOS pressure-storage identity. '
          'It does not validate gas-solid interface physics or resolve momentum energy dissipation.')

if __name__=='__main__':main()
