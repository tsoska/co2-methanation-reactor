"""Stage 10: standalone isothermal nonlinear spherical pellet FVM verification.

Run: uv run python run_pellet_fvm_stage10.py
Does NOT run/modify the full 2D reactor and does NOT replace Stage 9 Thiele.
"""
from pathlib import Path
import json
import numpy as np
from src.models.reactor_2d.solvers.transient._pellet import (
    SphericalPelletEffectiveness, spherical_effectiveness,
)
from src.models.reactor_2d.solvers.transient._pellet_fvm import SphericalPelletFVM
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from archive.legacy_scripts.run_transient_stage9 import build


def main():
    D=1e-7;R=1e-3
    phi=R*np.sqrt(0.4/D)
    exact=float(spherical_effectiveness(phi))
    data={'analytical_first_order_phi':phi,'analytical_first_order_eta':exact}
    print('STAGE 10: standalone spherical nonlinear pellet FVM (NOT yet coupled to reactor)',flush=True)
    for n in (6,12,24):
        out=SphericalPelletFVM(R,D,[-1,1,0],n).solve([100,0,10],lambda c:0.4*c[0])
        data[f'first_order_{n}_eta']=out.effectiveness_factor
        data[f'first_order_{n}_absolute_eta_error']=abs(out.effectiveness_factor-exact)
        print(f'[analytic n={n:2d}] eta_FVM={out.effectiveness_factor:.8f}, eta_exact={exact:.8f}, error={abs(out.effectiveness_factor-exact):.3e}',flush=True)
    model=build(False,False)
    rhs=TwoTemperatureErgunEOSSpatialRHS(model)
    concentrations,tg,ts=rhs.initial_two_temperature_fields()
    pressure=float(rhs.flow.snapshot(concentrations,tg).axial_pressure_Pa[0])
    surf=concentrations[:,0,0].copy()
    old=SphericalPelletEffectiveness(model,D)
    rate_fn=lambda c: old.intrinsic_rate(c,550.,pressure)
    rate_surface=rate_fn(surf)
    eta_thiele,phi_thiele=old.correction(surf,rate_surface)
    data.update({'intrinsic_rate_mol_m3cat_s':rate_surface,
                 'thiele_surrogate_eta':float(eta_thiele),
                 'thiele_surrogate_phi':float(phi_thiele),
                 'pellet_radius_m':R,'effective_diffusivity_m2_s':D,
                 'surface_pressure_Pa':pressure,
                 'boundary_species_mol_m3':{key:float(val) for key,val in zip(model.species_order,surf)}})
    cases={}
    for n in (4,8,12):
        print(f'[methanation n={n}] solving nonlinear pellet FVM...',flush=True)
        out=SphericalPelletFVM(R,D,model.stoichiometric_vector,n).solve(surf,rate_fn)
        data[f'methanation_{n}_eta']=out.effectiveness_factor
        data[f'methanation_{n}_rate_mol_m3cat_s']=out.volume_average_rate_mol_m3cat_s
        data[f'methanation_{n}_max_species_residual_mol_m3_s']=out.mass_balance_residual_mol_m3_s
        data[f'methanation_{n}_nfev']=out.nfev
        print(f'  eta={out.effectiveness_factor:.7f}, r_vol_avg={out.volume_average_rate_mol_m3cat_s:.6f} mol/m3cat/s, residual={out.mass_balance_residual_mol_m3_s:.3e}',flush=True)
        cases[n]=out
    print(f'[compare] Thiele surrogate eta={eta_thiele:.7f}, nonlinear pellet FVM eta(n=12)={cases[12].effectiveness_factor:.7f}')
    outdir=Path('results');outdir.mkdir(exist_ok=True)
    file=outdir/'stage10_pellet_fvm_benchmark.npz'
    arrays={'surface_concentration_mol_m3':surf}
    for n,res in cases.items():
        arrays[f'r_centers_m_{n}']=res.r_centers_m
        arrays[f'C_species_mol_m3_{n}']=res.concentration_mol_m3
        arrays[f'rate_mol_m3cat_s_{n}']=res.rate_mol_m3cat_s
        arrays[f'surface_flux_mol_m2_s_{n}']=res.surface_flux_mol_m2_s
    np.savez_compressed(file,**arrays)
    data['limitations']='Independent steady isothermal pellet-scale FVM; equal D; fixed total pressure with Stefan correction; fixed surface concentrations; NOT coupled to the film or 2D transient; no intrapellet heat transfer/storage or experimental validation.'
    file.with_suffix('.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    print('Saved:',file)

if __name__=='__main__':
    main()
