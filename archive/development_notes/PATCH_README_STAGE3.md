# Patch 3 — Discontinuous inlet-composition step and conservation verification

**Prerequisites:** Apply patches 1 and 2 first. This ZIP contains only the six
modified/new files of Stage 3 and does not remove any original files.

## Install (Windows PowerShell)

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
# Optional backup (once):
Copy-Item . ..\methanation_reactor_backup_before_patch3 -Recurse
Expand-Archive -Path ..\methanation_stage3_patch.zip -DestinationPath . -Force
uv run python -m unittest discover -s tests -p 'test_transient*.py' -v
uv run python run_transient_stage3.py
```

Expected: 16 tests passed; results/transient_stage3_inlet_step.npz created.

## New functionality

- `inlet_step_time_s` and `inlet_step_mole_fractions` optional settings in
  `FullChemistry2DConfig.from_flat`.
- At the step, BDF solves *two separate time intervals* and restarts on the
  new smooth RHS without introducing a discontinuity in the reactor state.
- A species-only step is deliberate: inlet P, T, u, and heat capacities stay
  frozen. This is intended as a nonreactive transport/conservation benchmark.
- Inlet mole fractions must be a dictionary with known species, nonnegative,
  finite entries and total 1. Missing species imply zero.
- Numeric tests verify nonreactive species integral balances, a step exactly
  at an output timestamp, positivity of the nonreacting step response, and the
  fixed-P EOS consistency in the nonreactive, isothermal benchmark.

## Example (nonreactive)

The scenario runs with Nz=20, Nr=4, L=2 m, inlet T=550 K and P=20 bar,
turning off both reaction and wall exchange to isolate transport.
At t=0.05 s, the inlet species fractions change from
`CO2=0.20, H2=0.78, N2=0.02` to `CO2=0.10, H2=0.78, N2=0.12`.

Representative output (from local verification):

```
Step at: 0.05 s
Frozen superficial velocity: 9.3159 m/s
Approx. residence time L/u: 0.2147 s
 t=0.050s; x_CO2,out=0.200000
 t=0.100s; x_CO2,out=0.198993
 t=0.200s; x_CO2,out=0.100526
 t=0.300s; x_CO2,out=0.100000
max EOS mismatch: 1.3e-15
```

The response is smoother than a perfect plug-flow delay because an upwind
finite volume discretization produces numerical diffusion, especially at
coarse Nz. Perform mesh convergence before interpreting breakthrough shape.

## IMPORTANT limitations

- This is **not** a full flow/momentum solver, and no Navier–Stokes/Ergun
  pressure–velocity coupling is included yet.
- The frozen-P/frozen-u model violates the ideal-gas EOS/continuity under
  reacting, heated, or cooled conditions. The EOS-mismatch diagnostic is NOT a
  substitute for enforcing continuity and momentum.
- For the nonreacting isothermal test with mole fractions summing to 1,
  the EOS stays consistent, and the conservative FVM species balance can be
  tested independently.
- The existing steady workflow is unchanged. Validation against reactor
  experiments and literature is still pending.
