# Patch 10L — Wall-clustered radial finite-volume mesh

## Goal

The Stage 10J plots showed a sharp radial solid-temperature change near the
reactor wall. The independent Stage 10K analytical cylinder benchmark confirmed
that the uniform 6–16-cell radial meshes under-resolved the transient cooling
layer. Stage 10L introduces an optional nonuniform **reactor radial** FV mesh
(not a modification to the spherical catalyst pellet mesh).

The default remains the **exact previous uniform mesh**.

## Install

Extract the Stage 10L ZIP into the `methanation_reactor` project root. Preserve
the `src/` and `tests/` directory layout and allow the included script/config
files to update their prior versions. This does not delete results.

## Standalone cylindrical Robin benchmark

From the project root in PowerShell:

```powershell
uv run python run_transient_stage10l.py --t-end 0.1 --output-dir results\stage10l
uv run python -m unittest discover -s tests -p test_transient_stage10l.py -v
```

Outputs: CSV and JSON with per-grid errors and energy residual, plus two PNGs
(convergence and radial temperature profiles).

Optional separate **full reacting model** smoke test (2 axial x 6 radial,
4-shell pellet, film ON, 0.0002 s):

```powershell
uv run python run_transient_stage10l.py --grids 6,10 --powers 1,2 --coupled-smoke --no-plots
```

## Full two-temperature reactor study with stretched mesh

The Stage 10I runner now accepts `--radial-stretch-power` and saves the
actual radial face coordinates so its cylindrical FV field comparisons work.
For a full coupled simulation (film and nonlinear spherical pellet both on):

```powershell
uv run python run_transient_stage10i.py --studies reactor --reactor-grids 3x6,3x8,3x10 --film --t-end 0.1 --radial-stretch-power 2 --output-dir results\radial_stretched
```

Then plot with Stage 10J as before:

```powershell
uv run python run_transient_stage10j.py --input "results\radial_stretched\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" --output-dir "results\radial_stretched_profiles"
```

Stage 10J now loads the actual face locations from the Stage 10I NPZ file;
older uniform NPZ files remain compatible. Plotted line endpoints at r/R=1
are still linearly *extrapolated* diagnostics, **not** the Robin physical
surface temperature. The physically meaningful wall heat flux uses the
series resistance and the distance of the last cell center to the wall.

## Geometry and finite-volume numerics

For radial cell faces, `j=0..Nr`:

```
r_face(j)/R = 1 - (1 - j/Nr)^p
```

- `p=1`: uniform; exactly the previous results.
- `p>1`: cell concentration near the wall.
- valid range `1<=p<=4`; values around `1.5..2.5` are useful to test.
- physical centers `r_center=(r_face_left+r_face_right)/2`;
  annular volumes `pi*dz*(r_face_right^2-r_face_left^2)`;
  radial face flux uses distance `r_center[i+1]-r_center[i]`;
  gas enthalpy at a radial diffusion face is distance-weighted interpolated;
  Robin coefficient `h_eff=1/(1/h_wall + (R-r_last_center)/k)`.

These face fluxes cancel pairwise after volume weighting. The Ergun and film
closure use the correct annular weights. The axial grid remains uniform.
Steady-state `method_of_lines` and `fully_coupled` modes deliberately reject
nonuniform radial grids until their own separate operators are generalized.

## Verification performed for this patch

Independent Bessel-series benchmark at `t=0.1s`, `Nr=10`:

| Radial power | Outer cell width | L2 error (annular exact mean) | Wall-flux rel. error |
|---|---:|---:|---:|
| 1.0 | 1.2500 mm | 0.30443 K | 11.99% |
| 1.5 | 0.3953 mm | 0.08698 K | 1.95% |
| 2.0 | 0.1250 mm | 0.09281 K | 1.43% |
| 2.5 | 0.0395 mm | 0.08721 K | 1.21% |

FVM energy conservation: relative rate defects at machine precision.
Further verification: original Stage 10K tests remain green; a complete
reaction + film + local pellet FVM transient smoke run at stretched `2x6`,
`p=2` passed with energy defect about `4.55e-13 W` and species defect
`6.94e-18 mol/s`.

**Interpretation:** Wall clustering improves this isolated early-time radial
conduction test. It does *not* establish that any 6–16-cell mesh is converged
for the full reactive reactor, nor validate kinetics or actual film heat
transfer. Larger p also makes extremely thin wall cells (greater BDF
stiffness) and coarser interior cells; the optimal p must be checked with
reactor convergence studies. The reference is an independently exact solution
only for the isolated solid conduction/Robin physics.
