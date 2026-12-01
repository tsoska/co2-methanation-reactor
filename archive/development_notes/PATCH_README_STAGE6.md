# Patch 6 — FVM geometry bug fix & numerical verification

Prerequisites: **Patch 1–5 installed** on the local `methanation_reactor` project.
This ZIP contains only the files listed below, not a replacement for the whole project.

## Critical fix

`src/models/reactor_2d/solvers/transient/_flow.py`

The Ergun flow constructor used `np.asarray(radial_weights)` followed by in-place normalisation. When passed the reactor's `self.radial_denominator` (physical radial annulus area factors), the two arrays shared memory. Normalising the Ergun pressure-averaging weights inadvertently overwrote the FVM radial geometry factors. That affected the radial species and energy divergence operators. The fix is `np.array(radial_weights, dtype=float, copy=True)` before normalisation.

The existing tests did not detect this aliasing. Re-run prior transient cases and do not rely on prior radial profiles unchanged. The wall coefficient `wall_av` was computed before mutation and therefore did not itself change in that constructor, but the **radial energy transport** was wrong.

## New files

- `src/models/reactor_2d/solvers/transient/_verification.py`: budget audit based on **boundary FVM face fluxes** and reaction sources. Also independently compares instantaneous integrated rates from the assembled spatial RHS against boundary/source rates.
- `run_transient_stage6.py`: short temporal tolerance refinement and spatial self-convergence study, plus an analytic axisymmetric **Bessel/Neumann radial Laplacian** check. Saves JSON output.
- `tests/test_transient_verification.py`: tests for aliasing regression, geometric volume, radial second-order spatial operator, conservation, and error decay as time-history quadrature is refined.

No changes to the settings of your existing workflows in this patch. The Stage 6 audit only supports `flow_model='ergun_eos'`, `energy_model='enthalpy'`, and **no inlet composition step**. That limitation is enforced explicitly.

## Installation (PowerShell)

```powershell
cd C:\Users\georg\Downloads\methanation_reactor

# Recommended backup before replacing the one existing code file:
Copy-Item . ..\methanation_reactor_backup_before_patch6 -Recurse

Expand-Archive -Path ..\methanation_stage6_patch.zip -DestinationPath . -Force
```

## Tests and run

```powershell
uv run python -m unittest discover -s tests -p "test_transient*.py" -v
uv run python run_transient_stage6.py
```

`results/transient_stage6_verification.json` stores the numerical comparisons and balance diagnostics. Optionally:

```powershell
uv run python run_transient_stage6.py --full
```

On the developer-side snapshot of the project (with Patches 1–5 applied first), **40/40 tests passed**. The quick Stage 6 case used a simulated time of 0.05 s, `Ftot0=0.2 mol/s`, wall temperature 500 K, and h_wall=350 W/(m² K).

The analytic radial Neumann Bessel-mode test showed relative RMS errors approximately 1.96e-2, 4.96e-3, 1.26e-3, and 3.26e-4 for Nr=8,16,32,64. This demonstrates approximately second-order radial spatial-operator convergence independently of the chemical solver.

Tighter time-solver tolerances reduced pairwise errors. The full **reacting reactor** spatial self-convergence study, however, did **not** show monotonically declining grid-to-grid differences at these very coarse grid resolutions: this is **not** a grid-independent result. Use additional mesh refinement and an adequately resolved wall layer before drawing quantitative conclusions from hotspot/radial profiles.

Instantaneous integral FV budgets closed to floating point noise in this test (~1e-17 mol/s for species, ~1e-12 W for energy). Integrated time-history budget defects were larger (~0.3% maximum individual-species relative defect; ~0.16% relative energy defect) because rates were integrated with trapezoidal quadrature over saved time samples. The tests verify the defect decreases with finer time output sampling; this is distinct from BDF internal error.

Caveats: These are verification tests only — **not experimental validation**. The Ergun/EOS closure, pseudo-homogeneous heat capacity, constant effective transport properties and reaction model are retained. The next modeling milestone is heterogeneous two-temperature gas/solid physics after this verification milestone is accepted.
