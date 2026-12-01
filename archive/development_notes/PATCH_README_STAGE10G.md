# Patch 10G — Longer transient runs, exact FVM CO2-budget traces, rate attribution

This ZIP is **incremental**: apply it **after Patch 10F** at the root of the
`methanation_reactor` project.  It adds a runner, a postprocessing module,
and tests; it does **not** change reactor or pellet governing equations,
kinetic parameters, initial conditions, or numerical discretizations.

## Install (Windows PowerShell)

Copy `methanation_stage10G_patch.zip` to `C:\Users\georg\Downloads` and run:

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage10G_patch.zip -DestinationPath . -Force
uv run python -m unittest tests.test_transient_stage10g -v
```

## Run

Default: **one** complete warm-start BDF integration. Unlike Stage 10F, it does
not do the expensive cold baseline automatically.

```powershell
# Reproduce the 0.1 s, 3x3, film-on diagnostic case:
uv run python run_transient_stage10g.py --grid 3 --film --t-end 0.1 --outputs 31

# First longer physical transient. Start with the existing pilot mesh:
uv run python run_transient_stage10g.py --grid 3 --film --t-end 1 --outputs 61

# Optional BDF/initial-guess checks (additional integrations and CPU cost):
uv run python run_transient_stage10g.py --grid 3 --film --t-end 0.1 --cold-check --tight-reference

# More demanding BDF tolerances:
uv run python run_transient_stage10g.py --grid 3 --film --t-end 1 --rtol 1e-6 --atol 1e-8
```

Other options: `--max-step`, `--pellet-shells`, `--rate-samples`,
`--audit-samples`, `--no-plots`, `--grid` (2..5), `--outputs`.
`--outputs` selects reporting times, not the internal BDF step.
`--film` enables coupled gas-film and pore transport; without it the model
still includes the spherical pellet but not the outer gas film.

## What gets saved

In `results/stage10g_{film|nofilm}_{grid}x{grid}_t{duration}s`:

* `.json`: solver statistics, final mass-balance components, inlet-flow mismatch,
  maximum semidiscrete residual, independent quadrature estimate,
  final kinetic contributions and optional comparison summaries.
* `.npz`: every saved time of FV mass-flux terms, CO2 inventory and
  gas/solid temperatures and gas species, plus controlled local rate contrasts.
* `_co2_balance.png`: maximum temperatures; CO2 boundary deficit, reaction and
  inventory contributions; actual FV vs nominal inlet flow; accumulated CO2.
* `_rate_attribution.png`: the reaction rate at the **initial maximum-rate
  cell**, rate-change decomposition, concentration changes and catalyst
  temperature/axial EOS pressure.
* `_solver_comparison.png`: optional, only with `--cold-check` and/or
  `--tight-reference`.

## Exact meaning of CO2 diagnostics

With reaction-consumption rate `R >= 0` and CO2 inventory `N`:

```text
instantaneous semidiscrete identity:
  F_in,FVM - F_out,FVM = R + dN/dt

divide by positive F_in,FVM:
  X_boundary = X_reaction + X_inventory
```

`F_in,FVM` **includes both advective and diffusive CO2 flux** at the entrance;
`F_out,FVM` is the sum at the outlet (the current model has a zero outlet
diffusive-flux BC). These are taken directly from the FV operators that
evaluate the reactor RHS. Thus the `CO2_balance_defect` is an **algebraic
semidiscrete identity**, not an independent physical verification.

The additional inventory-vs-integrated-net-flux comparison is less tautological:
it uses *trapezoidal integration over stored output times*, so its defect also
contains output-sampling/quadrature error. Refine `--outputs` to test it.

**Inlet distinction:** the feed specification `Ftot0 * y_CO2,in` is an initial
nominal inlet target, whereas EOS+Ergun and the inlet-gradient boundary
conditions determine the instantaneous actual FV inlet flux. These can
differ! The former Stage 10F apparent conversion divided outlet flow by the
nominal input. Stage 10G saves **both** the nominal indicator and the new
conservative FV boundary deficit; they are not interchangeable.

In an unvalidated **3x3, film-on, 0.1 s pilot** run, the diagnostic gave:

| At t=0.1 s | Value |
| --- | ---: |
| Nominal CO2 inlet | 0.040000 mol/s |
| Actual FV CO2 inlet | 0.042729 mol/s |
| Old outlet / nominal-inlet deficit | 9.861% |
| Conservative FV boundary deficit | 15.618% |
| Reaction consumption / actual inlet | 34.788% |
| Inventory rate / actual inlet | -19.171% |

This illustrates why **9.861% is not instantaneous chemical conversion**.
The net stored CO2 inventory is decreasing, so reaction consumption exceeds
the instantaneous boundary flow deficit. Pilot numbers have not been checked
for spatial, pellet-shell, temporal, or physical validation.

## Why can the pellet reaction rate fall while T_s rises?

At the **same initial maximum-rate cell**, Stage 10G computes three
independently converged local pellet solutions:

```text
initial  r0     = r(C0, Ts0, p0)
held-Ts r_hold = r(Ct, Ts0, pt)
actual  rt     = r(Ct, Tst, pt)

reaction change       = rt - r0
composition+pressure  = r_hold - r0
solid-temperature     = rt - r_hold
```

These two effects **add algebraically** to the net rate change. Because the
kinetics are nonlinear, the attribution depends on the order of the contrasts.
It does **not** separate concentration from EOS pressure, nor give a causal
decomposition of a dynamically coupled reactor trajectory.

For the same 3x3 pilot, these rate contributions were approximately
`+0.457` from solid-temperature increase and `-0.578` from the grouped
composition/pressure changes, hence a net decline of `-0.120` mol/(m3cat s).
Other cells can behave differently; 3x3 does not resolve hotspot migration.

## What is **not** established

* No quantitative grid, pellet-shell, or BDF-tolerance convergence.
* No independent experimental kinetic/transport validation.
* Quasi-steady, isothermal pellets with equal `D_eff` and simplified Stefan
  corrections; no intrapellet transient mass/energy storage.
* No guarantee that warm-start follows the same branch through
  ignition/extinction or multistability.
* The balance identity says the *implemented* equations conserve CO2, **not**
  that physical boundary conditions and prescribed feed match measurements.

Recommended next step after comparing runs at 0.1 s and 1 s: inspect
model boundary conditions, then systematic time-, reactor-grid-, and
pellet-grid-convergence studies before interpreting reactor ignition behavior.
