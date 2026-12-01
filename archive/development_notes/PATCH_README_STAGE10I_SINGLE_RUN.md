# Stage 10I single-run fix

The original Stage 10I required >=2 refinement levels. This small patch
removes that restriction and allows one reactor grid (or one pellet-shell
level) to be run without a redundant long simulation.

## Install
Copy `run_transient_stage10i.py` into your `methanation_reactor` root,
replacing the existing Stage 10I script. Optionally back up the old file.
It is based on the Stage 10L version of this script. No files under src/
are modified, and all multi-grid runs continue to work as before.

## Single reactor run

```powershell
uv run python run_transient_stage10i.py --studies reactor --reactor-grids 8x12 --pellet-shells 6 --film --t-end 5 --outputs 81 --radial-stretch-power 2 --output-dir "results\long_time_t5"
```

Expected output files: JSON, CSV, NPZ. No convergence PNG is generated
for a one-level study (there is no second grid to compare). To plot
transient traces, use the time/temperature arrays stored in NPZ.

## Caution
This run re-integrates from the model initial condition to t=5s. It
does not restart from a previously computed t=1s checkpoint.
