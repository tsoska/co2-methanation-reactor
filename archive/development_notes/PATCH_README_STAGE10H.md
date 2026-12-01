# Patch 10H — EOS/Ergun inlet boundary audit and optional fixed molar feed

This is an **incremental ZIP**: apply it **after Patch 10G** to the root
of `methanation_reactor`. The default flow model and all existing runners
remain unchanged. The additional boundary mode is **opt-in**.

## Install (Windows PowerShell)

Copy `methanation_stage10H_patch.zip` to `C:\Users\georg\Downloads`:

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage10H_patch.zip -DestinationPath . -Force
uv run python -m unittest tests.test_transient_stage10h -v
```

## Run and inspect

By default, Stage 10H runs **two warm-start BDF simulations**, one for
each inlet boundary mode, with matching reactor/pellet grids, kinetics,
feed composition, cooling, initial fields, and fixed outlet pressure:

```powershell
# Quick pilot (initially use 3x3, 4 pellet shells, physical time 0.1 s):
uv run python run_transient_stage10h.py --grid 3 --film --t-end 0.1 --outputs 31

# Compare longer transient responses:
uv run python run_transient_stage10h.py --grid 3 --film --t-end 1 --outputs 61

# New boundary only, if no A/B comparison is wanted:
uv run python run_transient_stage10h.py --grid 3 --film --t-end 0.1 --fixed-only

# Optional common fixed outlet pressure, independent of nominal Ergun estimate:
uv run python run_transient_stage10h.py --grid 3 --film --t-end 0.1 --outlet-pressure-bar 19.4
```

Additional flags: `--rtol`, `--atol`, `--max-step`, `--pellet-shells`,
`--audit-samples`, `--no-plots`, `--output-dir`. As before, `--outputs`
controls reporting times, not the internal BDF time steps.

For any custom model built through `FullChemistry2DConfig.from_flat`, use
`inlet_flow_mode="fixed_molar_flow"` to enable the new mode;
`inlet_flow_mode="fixed_pressure"` is the backward-compatible default.

## Boundary conditions: what actually changes?

Both modes solve the same cell-conservative transient species balance,
two-temperature energy equations, quasi-steady pellet diffusion/reaction,
and radial-average EOS/axial Ergun momentum closure. Only the *inlet*
hydraulic/species boundary closure changes:

| | Original `fixed_pressure` (default) | New `fixed_molar_flow` |
| --- | --- | --- |
| Inlet pressure | **Prescribed** by inlet config (`Pin`) | **Computed dynamically** by Ergun |
| Outlet pressure | Prescribed or initially inferred | **Same prescribed or inferred** value |
| Total inlet molar flow | Result of EOS/Ergun and species FV boundary fluxes | **Prescribed** `Ftot0` at **every time** |
| Species inlet flow | Gas composition Dirichlet plus separate axial diffusive flux | Each **total** incoming species flux prescribed as `Ftot0*x_i,in` |
| Axial inlet diffusion | Dirichlet-gradient contribution, may be nonzero | No extra diffusive flux (Danckwerts-like total flux BC) |
| Inlet gas enthalpy | Inlet gas at `T_in` | Same gas inlet temperature `T_in` |

In the original mode, the configured feed rate helps **infer a reference
outlet pressure** from a simplified isothermal Ergun estimate. Afterward,
both pressures stay fixed. As the reactor concentrations and temperatures
evolve, the Ergun velocity, advective flux, and inlet diffusive species
flux can change. Thus a configured nominal `Ftot0=0.2 mol/s` does **not**
necessarily imply `Ftot,FVM(t)=0.2 mol/s`.

In the new mode, inlet flux per species is fixed exactly:

```text
N_i,in,FVM = Ftot0 * x_i,in / A
F_i,in,FVM = Ftot0 * x_i,in
sum_i F_i,in,FVM = Ftot0
```

The inlet pressure is **not** independently fixed. It is the unique
positive solution of the first half-cell Ergun relation:

```text
u_in = Ftot0 * R * T_in / (A * Pin(t))
rho_in = Pin(t) * M_in / (R * T_in)
rho_face = (rho_in + rho_first_cell) / 2

(Pin(t) - P_first_cell(t)) / (dz/2)
    = a * u_in + b0 * rho_face * u_in * abs(u_in)
```

`a` and `b0` are the existing viscous and inertial Ergun coefficients.
The right-hand first-cell pressure and density come from **current**
EOS-weighted gas concentrations/temperatures; the outlet pressure still
enters the final Ergun half-cell. Inlet mass transfer is specified as a
**total species flux**, avoiding double-counted inlet axial diffusion.

**Important:** pressure-controlled and mass-flow-controlled experimental
systems can legitimately have **different** boundary conditions. The old
mode is *not automatically unphysical*: it represents a pressure reservoir.
The new mode is preferable if the feed is controlled by a mass-flow
controller and its molar flow stays fixed. Neither mode is experimentally
validated solely by exact discrete conservation.

## Files written by the new runner

Under `results/stage10h_{film|nofilm}_{grid}x{grid}_t{duration}s`:

* `.json`: per-mode exact/nominal inlet flow, inlet/outlet pressures,
  Ergun inlet residual, conservative CO2 budget and energy checks.
* `.npz`: detailed per-time traces and reactor fields for both modes;
  keys are prefixed `fixed_pressure_...` or `fixed_molar_flow_...`.
* `_boundary_comparison.png`: total FV inlet molar flow vs nominal;
  inlet pressure; CO2 FV inlet flow; gas/solid maximum temperatures.
* `_reaction_comparison.png`: conservative FV outlet deficit,
  reaction consumption, CO2 accumulation and maximum pellet reaction rate.

For either mode, the semidiscrete identity is

```text
F_CO2,in,FVM - F_CO2,out,FVM = R_CO2 + dN_CO2/dt .
```

The reported algebraic residual is constructed from the **same** flux
operators as the RHS, so numerical zero verifies implementation of the
finite-volume balances; it does not verify the empirical physical model.

The `inlet_molar_flow_EOS_mol_s` output is the **hydraulic** estimate
`u_in * Pin * A / (R * T_in)`; `inlet_total_FVM_mol_s` is the *actual*
sum of species advective+diffusive fluxes. These agree identically in the
new mode, but can differ in pressure mode because of axial diffusion.

Example from an **unvalidated** 3x3, film-on pilot at `t=0.1 s`, with the
same outlet pressure of about 19.3754 bar:

| Output | Fixed pressure | Fixed molar flow |
| --- | ---: | ---: |
| Inlet pressure at final time | 20.0000 bar | 19.9231 bar |
| FV inlet total flow at final time | 0.213644 mol/s | 0.200000 mol/s |
| FV inlet CO2 flow at final time | 0.042729 mol/s | 0.040000 mol/s |
| CO2 FV boundary deficit at final time | 15.618% | 16.365% |
| Maximum solid temperature | 550.749 K | 550.743 K |
| Maximum CO2 FV balance defect (all saved times) | 8.7e-18 mol/s | 5.2e-18 mol/s |

The different CO2 deficit fractions are **not** necessarily equal to
instantaneous reaction conversion: gas inventory accumulation contributes
to each, as Stage 10G demonstrated. These differences reflect two boundary
models, not a demonstrated improvement in experimental prediction.

## What remains to be checked scientifically

1. Reactor grid (axial/radial), pellet-shell and BDF-tolerance convergence.
2. Compare to a real feed system: controlled molar flow vs reservoir
   pressures; measure inlet pressure, temperature and compositions.
3. Test pressure drop against Ergun experiments/bed correlations and
   account for radial nonuniformity as required.
4. Still quasi-steady *isothermal* pellets with simplified Stefan flow
   and equal effective diffusivities; no intrapellet thermal transients.
5. No mechanism/kinetics validation, nor proof of ignition/extinction
   branches or dynamic stability.

The optional mode presently targets `energy_model="two_temperature"`
and a time-independent feed composition. An attempted fixed-flow run
with legacy energy or inlet composition steps deliberately raises an
error until those additional combinations are audited.

