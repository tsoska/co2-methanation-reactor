# Patch 10E — BDF profiling, pressure-coupling sparsity fix, pellet warm starts

Install **on top of a working Patch 10D**. This is an incremental patch, not a
standalone project. Keep `run_transient_stage10b.py`: the newer runners import
its `build()` function.

## Changes

1. **Correct global BDF Jacobian sparsity.** The original two-temperature
   pattern omitted the dependence of solid chemical energy on the axial
   EOS-pressure average, which depends on gas concentrations and gas
   temperature in every radial cell of the same axial layer. This patch adds
   the missing entries. The existing BDF `jac_sparsity` was already in use;
   we are *correcting* it, not adding a global analytical Jacobian.
2. **Optional nonlinear-pellet warm starts.** `pellet_fvm_warm_start` defaults
   to `False` (backward compatible). When `True`, the previous converged
   intra-pellet concentration profile (and, for film, reaction extent) is used
   ONLY as a starting iterate. Each new pellet BVP is fully re-solved with
   the original residual acceptance criteria; rates are never memoized.
   Large changes in inlet state are rejected, and a failed warm solve retries
   from the original cold initial guess.
3. **Full BDF profiler.** `run_transient_stage10e.py` records total wall time,
   actual RHS calls including numerical-Jacobian evaluations, BDF `nfev`,
   `njev`, `nlu`, pellet-solver time, local nonlinear evaluation counts, and
   the number of warm starts/fallbacks. Benchmark results are saved as JSON.
4. **Global sparsity audit.** `--audit-sparsity` checks sampled finite-difference
   Jacobian columns for missing declared entries at the initial state.
   Passing the audit is a spot-check, not proof for all possible states.

## Installation in Windows PowerShell

With your active project at `C:\Users\georg\Downloads\methanation_reactor`, put
`methanation_stage10E_patch.zip` in `C:\Users\georg\Downloads` and run:

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage10E_patch.zip -DestinationPath . -Force
```

The ZIP includes only the nine listed new/modified files, with paths relative
to the project root. No existing results, `.venv`, or unrelated files are
removed.

## Verification

```powershell
uv run python -m unittest tests.test_transient_pellet_fvm tests.test_transient_pellet_fvm_coupled tests.test_transient_pellet_fvm_fast tests.test_transient_pellet_fvm_jacobian tests.test_transient_pellet_fvm_warm_start -v
```

Expected: **26 tests**, `OK`.

Full BDF comparison without film:

```powershell
uv run python run_transient_stage10e.py --grid 3 --full --audit-sparsity
```

With film:

```powershell
uv run python run_transient_stage10e.py --grid 3 --film --full --audit-sparsity
```

For more stable timings, add `--repeats 3` (the script compares medians). Use
`--grid 2` for quicker smoke tests. The runner always runs full BDF; `--full`
is accepted for compatibility with the previous runner.

The performance option is available in the general configuration through:

```python
FullChemistry2DConfig.from_flat(pellet_fvm_warm_start=True, ...)
```

## Local verification of this patch (Linux, Python 3.12 / SciPy 1.17)

| 3x3, 4-shell pellets, t_end=0.0002 s | Cold | Warm | Speedup |
|---|---:|---:|---:|
| Film OFF | 7.112 s | 1.497 s | 4.75x |
| Film ON | 4.108 s | 1.300 s | 3.16x |

Maximum gas-temperature differences were roughly `1.91e-11 K` (film OFF)
and `4.55e-13 K` (film ON). Pellet residuals and reaction rates agreed to
solver precision. On the 3x3 no-film benchmark, 88 actual RHS calls were
recorded, while SciPy reported `nfev=12`; approximately 7.067 s of the cold
7.112 s wall time was spent on pellet evaluations. Thus warm starts target
the demonstrated hotspot.

Numerical sparsity audits covered **every column** at the initial state for
2x2 and 3x3, film OFF/ON, and found no undeclared dependencies after the fix.
The 26 focused tests passed. Hardware-dependent speedups are not guaranteed.

## Important limitations

- Warm starts may affect which branch is reached if a nonlinear pellet model
  develops multiple solutions. Compare to cold starts for ignition/extinction
  studies; do not enable this option blindly in a hysteretic parameter sweep.
- The model still assumes quasi-steady isothermal pellets, equal pore
  diffusivities, simplified Stefan flow, and current gas/solid interface laws.
- `t_end=0.0002 s` is intentionally a performance smoke test. It is **not**
  evidence of temporal/spatial convergence or experimental validation.
- A full analytical global BDF Jacobian is **not included** in this patch.
  Profiled data suggest that local pellet nonlinear solves dominate these
  small-grid tests. Later work can investigate implicit pellet sensitivities,
  better global Jacobians, and larger grids after this benchmark is repeated.
