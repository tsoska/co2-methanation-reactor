# Patch 10I — Transient 2D reactor numerical-convergence campaign

**Incremental patch** for `methanation_reactor`, to be installed **after 10H**.
The governing equations, kinetics, pellet solver, inlet and outlet boundary
conditions remain unchanged. This patch adds a sweep runner, exact geometric
comparison norms, tests, and the ability for `run_transient_stage10b.build()`
to accept independent `nz` and `nr` (its old square `grid` still works).

## Installation (Windows PowerShell)

Copy `methanation_stage10I_patch.zip` into `C:\Users\georg\Downloads`:

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage10I_patch.zip -DestinationPath . -Force
uv run python -m unittest tests.test_transient_stage10i -v
```

## Three numerical studies

1. **Reactor grid:** vary `(Nz,Nr)` while fixing pellet resolution and BDF
   tolerances. Grids can be square or rectangular, so axial and radial
   refinements can be isolated.
2. **Pellet grid:** vary the number of nonlinear spherical FVM pellet shells
   while holding the reactor mesh and BDF tolerances fixed.
3. **Time solver:** multiply **both** BDF `rtol` and `atol` by decreasing
   factors at fixed reactor and pellet grids. Saved outputs are held identical;
   BDF's *adaptive internal steps* are still chosen by the solver.

All cases use the same physical duration, feed/geometry/cooling/kinetics and
initial condition convention. By default, the **fixed-molar-flow** inlet
condition from Stage 10H is used. `--inlet-flow-mode fixed_pressure` is
available for a separate pressure-reservoir comparison (not mixed within
one convergence study).

### Suggested progression

Start with an inexpensive smoke test:

```powershell
uv run python run_transient_stage10i.py --reactor-grids 2x2,3x2 --pellet-shells 4,5 --tolerance-factors 1,0.1 --t-end 0.0002 --outputs 3
```

Then try a physical-time comparison on the existing pilot case:

```powershell
uv run python run_transient_stage10i.py --film --t-end 0.1 --outputs 31 --reactor-grids 3x3,4x4,5x5 --pellet-shells 4,6,8 --tolerance-factors 1,0.3,0.1
```

After assessing cost/results, repeat at 1 s (may take several minutes):

```powershell
uv run python run_transient_stage10i.py --film --t-end 1 --outputs 61
```

If 5x5 or 8-shell cases are slow, **run one study at a time**:

```powershell
# Axial refinement ONLY: Nr=3 throughout
uv run python run_transient_stage10i.py --studies reactor --film --reactor-grids 3x3,4x3,5x3 --t-end 0.1

# Radial refinement ONLY: Nz=3 throughout
uv run python run_transient_stage10i.py --studies reactor --film --reactor-grids 3x3,3x4,3x5 --t-end 0.1

# Pellet and BDF comparisons; reactor grid stays 3x3
uv run python run_transient_stage10i.py --studies pellet,time --film --t-end 0.1
```

Additional flags: `--inlet-flow-mode`, `--max-step`, `--rtol`, `--atol`,
`--outlet-pressure-bar`, `--output-dir`, `--no-plots`.

## Efficiency: baseline is reused

The first entry of `--reactor-grids`, the first entry of `--pellet-shells`
and `1` as the first tolerance factor define the common baseline. It is
integrated **once** and reused for all three studies. For the default
3+3+3 levels, there are therefore **7** unique BDF integrations, not 9.

Each list must be ordered from coarse to fine:

* Reactor grids must have **strictly increasing numbers of FV cells**.
* Pellet shells must strictly increase.
* Tolerance factors must start at `1` and strictly decrease.

This ordering defines the **finest tested solution**, which is used as a
**surrogate** for comparison. It does *not* certify the continuum solution.

## Outputs and interpretation

Under `results/stage10i_{film|nofilm}_{boundary-mode}_t{duration}s`:

* `.json`: every case configuration, BDF timing/nfev, endpoint physical
  metrics and errors **against the finest tested** level **and against the
  next finer** level. A much more informative report than just one error.
* `.csv`: compact comparison table for Excel or other statistical analysis.
* `.npz`: saved-time maximum gas/solid temperatures, final `(Nz,Nr)` gas/
  solid temperature and species fields, axial/radial grid coordinates.
* One `_reactor_convergence.png`, `_pellet_convergence.png`,
  `_time_convergence.png` per active study (unless `--no-plots`).

Endpoint metrics include:

* Maximum `Tg` and `Ts` in Kelvin.
* Local peak pellet reaction rate, mol/(m³ catalyst·s).
* Actual FV CO2 inlet and outlet fluxes, reaction consumption and the
  total CO2 inventory.
* FV boundary deficit, reaction fraction, and **inventory fraction**. In a
  transient, boundary deficit is not automatically true reaction conversion.
* Solid hotspot location in `z` and `r`, inlet/outlet pressure.
* FV species and gas/solid energy-budget defects.

### Comparing unequal meshes correctly

A `3x3` array cannot be subtracted directly from a `5x5` array. Nor can
we ignore radial weights in an axisymmetric cylinder. For each pair, 10I
forms a **common refinement of the axial and radial cell boundaries** and
interprets the FV field as piecewise constant over each cell.

The physical cell volume is

```text
dV = pi * (r_right^2 - r_left^2) * (z_right - z_left)
```

The volume-weighted errors are

```text
L1   = sum(|u_A-u_B| dV) / Vtot
L2   = sqrt(sum((u_A-u_B)^2 dV) / Vtot)
Linf = max(|u_A-u_B|)
```

`L1`, `L2` and `Linf` are computed for `Tg`, `Ts` and **every species
concentration**, over **all stored physical output times**, with separate
final-time values. The differences include error from piecewise-constant
field representations; they are not a direct estimate of the exact PDE
error. This is appropriate for testing mesh sensitivity.

As an additional simpler comparison, the report contains signed and absolute
changes in physical endpoint metrics, making it easy to see non-monotonic
changes, as well as hotspot-location shifts.

## Cautions before claiming grid independence

* **Two levels are a sensitivity check, not convincing convergence.** Prefer
  at least three successively refined levels and watch differences decrease.
* Refining `Nz` *and* `Nr` together does not identify which direction
  requires resolution; run the separate axial and radial examples above.
* Fine-grid peaks and hotspot coordinates may jump between FV cell centers;
  use volume-integrated metrics alongside local maxima.
* If the pellet grid is underresolved, changing reactor cells can give a
  misleading plateau; investigate pellet and reactor separately.
* BDF `rtol`/`atol` constrain local temporal error estimates, not the true
  reactor PDE error. Tightening them cannot correct an underresolved mesh.
* Fixed time `0.1 s` or `1 s` is a **transient snapshot**: it is not
  necessarily a steady state. Check longer time until inventory rates settle.
* FV mass/energy closure checks the *implemented equations*, not the validity
  of kinetic parameters, gas-film correlations, isothermal quasi-steady
  pellet assumptions or Ergun/EOS approximations.

Recommended next investigation **after** these reports: decide where mesh
refinement changes predictions materially; then examine physically relevant
operating points and ignition/extinction behavior with appropriately resolved
transients.
