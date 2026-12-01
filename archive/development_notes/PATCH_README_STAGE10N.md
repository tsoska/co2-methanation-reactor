# Patch 10N — Wall heat-flux convergence of the reacting 2D reactor

## Context

Stage 10M demonstrated decreasing spatial differences in FV means for
`3x6`, `3x8`, `3x10`, `3x12` (graded radial mesh with power `p=2`).
Stage 10N examines a physically important quantity affected directly by the
near-wall solid temperature gradient: **heat leaving the solid through the
Robin-cooled cylindrical wall**.

## No new simulation needed

Copy the four files from this patch into the existing `methanation_reactor`
folder, keeping the `src` and `tests` subfolders intact.
The patch ADDS files only; it requires Stages 10L and 10M already installed.

At your PowerShell prompt, from the root of `methanation_reactor`, run this
**single line**:

```powershell
uv run python run_transient_stage10n.py --inputs "results\radial_stretched\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" "results\radial_stretched_10_12\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" --output-dir "results\wall_flux_convergence"
```

Each `.npz` must have its paired `.json` in the same folder.  Stage 10N
reuses Stage 10M's checks of consistent physical conditions and repeated
`3x10` results. It *reconstructs only the algebraic FV operator*, never calls
the BDF integrator or pellet solver.

## Formula and sign

For the last radial solid control volume at each axial location:

    q_out(z) = h_eff * (Ts_last(z) - Tw),
    h_eff = 1 / (1/h_wall + (R - r_last_center) / lambda_r),
    T_surface(z) = Tw + q_out(z)/h_wall.

Positive `q_out` is **outward heat flow from the solid to the coolant**.
The total wall heat-loss rate is

    Q_out = sum_i [2*pi*R*dz_i*q_out(z_i)]  [W].

This is EXACTLY the discrete Robin coefficient used by the full production
two-temperature solid RHS. It does not use an extrapolated temperature from
a Stage 10J plot. The integrated wall source in the solid FV energy equation
must equal `-Q_out`; the script verifies this identity numerically.

The original Stage 10I outputs did not record the physical wall parameters.
To prevent silently recomputing historical heat flux with changed physics,
Stage 10N verifies the **original benchmark** values:

- `h_wall = 350 W/m²/K`
- `Tw = 500 K`
- `lambda_r = 0.55 W/m/K`

If these values have changed since the Stage 10I runs, Stage 10N stops with
a clear error rather than returning misleading diagnostics.

## Generated outputs

- `results/wall_flux_convergence/stage10n_wall_flux.json`: complete parameters,
  wall-flux profiles, surface temperatures, budgets, comparisons.
- `results/wall_flux_convergence/stage10n_wall_flux_summary.csv`: one row per grid,
  including integrated Q and differences from the finest TESTED mesh.
- `results/wall_flux_convergence/stage10n_wall_flux_profiles.csv`: q and physical
  Robin wall-surface temperature at each axial FV location.
- `results/wall_flux_convergence/stage10n_wall_flux.png`: plots of heat-loss
  convergence and wall-flux axial profiles.

## Tests

```powershell
uv run python -m unittest tests.test_transient_stage10n -v
```

**Limitations:** Comparison is radial only (`Nz=3`) at the final physical
time (`t=0.1 s`). Small successive-grid differences indicate convergence
trends, not an exact error or independence from axial/time/pellet resolution.
