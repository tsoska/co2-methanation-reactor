# Patch 2 — first executable 2D physical-time transient MOL

Prerequisite: install **Patch 1 first**. Patch 2 contains only replaced/new
files; it does not delete any of the previous files or steady workflows.

## Installation (PowerShell)

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
# Make backup BEFORE overwriting files:
Copy-Item . ..\methanation_reactor_backup_before_patch2 -Recurse
Expand-Archive -Path ..\methanation_stage2_patch.zip -DestinationPath . -Force
uv run python -m unittest discover -s tests -p "test_transient*.py" -v
uv run python run_transient_stage2.py
```

Expected: **11 tests** (4 scaffold and 7 new) passing; simulation output at
`results/transient_stage2_smoke.npz`.

## Numerical formulation and limitations

Spatial finite-volume 2D (axisymmetric): Nz axial slabs x Nr radial annuli,
cell centres z=(j+0.5)*dz, r=(k+0.5)*dr. Unknowns C_i and T.

 Species: eps*dC_i/dt = -div(u*C_i - eps*D_i*grad(C_i)) + (1-eps)*nu_i*r_kin
 Heat: [eps*rho_g*cp_g+(1-eps)*rho_cat*cp_cat]*dT/dt
       = -div(rho_g*cp_g*u*T - lambda*grad(T)) + Q_reaction.

Axial inflow: specified C_i and T in advective and diffusive fluxes.
Axial outflow: advective flux only, zero diffusive gradient.
Axis: radial zero flux. Wall: zero species flux; heat Robin via series
resistance from outer cell-centre to wall (lambda and wall h).

**Frozen hydrodynamics:** P, u, rho_g, cp_g computed once at the inlet.
NO continuity or EOS enforcement during chemical conversion. The result
reports max |sum(C_i)-P/(RT)|/[P/(RT)] over the bed at each output time.
This is a verified numerical prototype, NOT a validated predictive flow model.
The current reactor kinetics still requires independent calibration.

No inlet time variation; no separate gas/solid energies; no Ergun pressure
evolution; no external result format integration; no DDM yet.

The old steady solver remains available unchanged. The new result has a NEW
shape: T[Nt,Nz,Nr], C_i[Nt,Nz,Nr] (not the steady FullChemistry2DResult).
Do not feed it to old plotting code expecting a steady result.
