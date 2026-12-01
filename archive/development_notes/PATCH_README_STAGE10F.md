# Patch 10F — longer-time 2D transient verification

Incremental install **on top of Patch 10E**. This package contains only the
new/changed files. All existing patch runners still work because the default
`run_transient_stage10b.build()` settings are unchanged.

## What is new

1. **Configurable physical time** in `run_transient_stage10b.build`: `t_end_s`,
   `n_time_outputs`, `max_step_s`, `time_rtol`, `time_atol`. Defaults remain
   `0.0002 s`, two outputs and `max_step=0.0002 s` for backward compatibility.
2. **New `run_transient_stage10f.py`** to compare *full histories* with/without
   warm-start pellets, not just the final reactor snapshot.
3. **New diagnostics**: gas/solid maximum temperatures, axial/radial hot-spot
   position, CO2 inventory and outlet flow, apparent outlet CO2 conversion,
   pellet reaction-rate samples, and instantaneous species/total-energy rate
   budget checks at chosen times.
4. **Optional tighter BDF reference** with `--tight-reference`: additional
   warm run with rtol/10 and atol/10 (and max_step/2 if a max step is set).
   This is a numerical tolerance-sensitivity check, **not proof** of temporal
   convergence.
5. **Results and figures**: JSON summary, compressed NPZ containing time
   histories, `*_traces.png`, `*_comparison.png`, and, if requested,
   `*_tolerance.png`. `--no-plots` disables figure generation.

The existing BDF/PDE equations and catalyst model are unchanged by this patch.

## Installation (Windows PowerShell)

Put `methanation_stage10F_patch.zip` in Downloads:

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage10F_patch.zip -DestinationPath . -Force
```

## First validation runs

Start with a controlled 3×3 pilot before 4×4 or 5×5:

```powershell
uv run python -m unittest tests.test_transient_stage10f -v

uv run python run_transient_stage10f.py --grid 3 --t-end 0.01 --outputs 25 --tight-reference

uv run python run_transient_stage10f.py --grid 3 --film --t-end 0.01 --outputs 25 --tight-reference
```

If these converge and agree, extend time cautiously:

```powershell
uv run python run_transient_stage10f.py --grid 3 --film --t-end 0.1 --outputs 31
```

For longer or more expensive runs use `--warm-only` to skip the cold solver,
**after** validating warm/cold on shorter runs:

```powershell
uv run python run_transient_stage10f.py --grid 4 --film --t-end 0.1 --outputs 31 --warm-only
```

Options:

| Flag | Meaning |
|---|---|
| `--grid 3` | Square reactor mesh (2–5 for pilot runs) |
| `--t-end 0.01` | Physical final time in **seconds** |
| `--outputs 25` | Samples stored for plotting, **not fixed time steps** |
| `--max-step 0.001` | Optional maximum internal BDF step in seconds |
| `--rtol`, `--atol` | SciPy time integrator error tolerances |
| `--tight-reference` | Extra run with tenfold stricter BDF tolerances |
| `--rate-samples 15` | Saved instants at which nonlinear pellet rates are recomputed |
| `--audit-samples 3` | Saved instants at which FV budgets are checked |
| `--pellet-shells 4` | Radial cells per catalyst pellet |
| `--warm-only` | Skip cold baseline (then no warm/cold comparison) |
| `--no-plots` | Save only JSON/NPZ |

The runner uses SciPy's adaptive BDF. For example, `--outputs 25` does **not**
force 24 physical time steps. Use the `nfev` diagnostics and optionally
`--max-step`/`--tight-reference` to investigate temporal resolution.

## Interpretation: apparent conversion vs reaction extent

The outlet indicator shown in the plots is

```
X_CO2,apparent(t) = 1 - F_CO2,out(t) / F_CO2,in
```

where the outlet superficial velocity and radial-average concentration are
computed from the evolving Ergun/EOS fields. During a transient, the reactor
may accumulate or release CO2, so this is **not** the instantaneous fraction
of inlet CO2 that chemically reacted. Inward outlet flow marks this ratio as
undefined (NaN). The script separately samples the integral CO2 chemical
consumption rate, calculated from the reaction sources.

## Verification performed for this patch

Local Linux/Python 3.12 tests (hardware-dependent timings):

| Case | Cold BDF | Warm BDF | Max absolute Tg difference |
|---|---:|---:|---:|
| 2×2, no film, `t_end=0.001 s` | 1.780 s | 0.441 s | 1.48e-12 K |
| 2×2, film, `t_end=0.01 s` | 1.587 s | 0.613 s | 7.25e-7 K |
| 3×3, no film, `t_end=0.1 s` | 16.563 s | 5.154 s | 5.36e-8 K |
| 3×3, film, `t_end=0.1 s` | 15.678 s | 5.505 s | 4.37e-7 K |

The maximum instantaneous species-rate defects in these tests were below
`1.4e-17 mol/s` and total energy-rate defects below `1e-12 W`.
Warm/cold temperature differences are small compared with the configured
integration tolerances. This is **numerical agreement**, not experimental
validation or evidence of complete physical-time/spatial convergence.

## Limitations and research caution

- The catalyst pellets are quasi-steady and isothermal, using equal effective
  diffusivities and a simplified Stefan closure. Pellet heat/storage,
  deactivation, more complete momentum and interface models remain future work.
- Apparent outlet conversion is influenced by transient inventory and should
  not be confused with integrated reaction conversion.
- Hot-spot location on very coarse meshes is quantized to FVM cell centers;
  its motion is not yet a converged prediction.
- Warm-start guesses can affect branch selection in a multiple-root problem.
  For ignition/extinction studies, verify against cold starts and independent
  continuation/initial-condition tests.
- Tighter solver tolerances are only a sensitivity study. Meaningful
  ignition/extinction and physical prediction require further physical
  benchmarking, larger domains/time scales, and spatial/temporal convergence.
