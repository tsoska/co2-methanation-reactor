# Patch 10O — Axial FVM grid convergence at fixed Nr

## The study

Maintain all reactor physics, wall cooling, time tolerances, pellet shells,
film coupling, **Nr=12 and radial stretching p=2**. Vary only:

    Nz = 3, 4, 6, 8.

The `3x12` result ALREADY EXISTS in your earlier Stage 10I radial `3x10,3x12`
study, so **do not rerun it**. You need to simulate only `4x12,6x12,8x12`.

## Install

Unzip this patch into your existing `methanation_reactor` project. It ADDS
four files and does not overwrite any existing code. Stages 10L, 10M, 10N
must already be installed.

## Step 1: run only the NEW axial grids

PowerShell from the `methanation_reactor` project root (one line):

```powershell
uv run python run_transient_stage10i.py --studies reactor --reactor-grids 4x12,6x12,8x12 --film --t-end 0.1 --radial-stretch-power 2 --output-dir "results\axial_refined"
```

**Warning:** This is a real reacting/film/pellet BDF study and will take
significantly longer than Stage 10M/N postprocessing. Do not delete either
new `.npz` or paired `.json` data. The 8x12 run can be costly.

If runtime becomes a problem, run `4x12,6x12` first in `results\axial_refined`
and later run `6x12,8x12` in a **different** output folder, then pass all
three `.npz` paths to Stage 10O. It will check the repeated `6x12` case.

## Step 2: compare the OLD 3x12 to the NEW 4x12,6x12,8x12

PowerShell (one line):

```powershell
uv run python run_transient_stage10o.py --inputs "results\radial_stretched_10_12\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" "results\axial_refined\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" --nr 12 --output-dir "results\axial_convergence"
```

Stage 10O reads both Stage 10I `.npz`/`.json` pairs, **ignores `3x10` from
the old radial study**, and compares `3x12 -> 4x12`, `4x12 -> 6x12`,
`6x12 -> 8x12`. No reactor rerun is performed by Stage 10O.

## What is calculated

- Final-time (t=0.1 s) FV cell means for gas/solid temperature and all species.
- Exact conservative *axial* projection of fine FV cell averages onto each
  coarser axial control volume, accounting for cylindrical cell volumes.
- Volume-weighted `L1`, `L2`, `Linf` differences of the native coarse FV field
  and the restricted fine field (no cell-centre interpolation).
- Independent area-weighted conservative projection of the wall heat flux
  `q''_wall(z)` between differing axial surface segments.
- Total wall heat loss, axisymmetric radial averages `Ts(z)`, max Ts,
  and instantaneous CO2 FV boundary deficit (NOT transient conversion).

## Output files

- `results/axial_convergence/stage10o_axial_convergence.json`
- `results/axial_convergence/stage10o_axial_convergence.csv`
- `results/axial_convergence/stage10o_axial_convergence.png`
- `results/axial_convergence/stage10o_axial_profiles.png`

Send the JSON and both PNG files for evaluation. The resulting comparisons
are **not** an exact continuum solution or formal Richardson error. The
dependence on pellet resolution and time-step tolerance remains separate.

## Run tests

```powershell
uv run python -m unittest tests.test_transient_stage10o -v
```
