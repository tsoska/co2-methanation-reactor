# Axial transport sensitivity at 430 K

Run from the repository root containing pyproject.toml.
The scripts import the existing 1D solver. Use PowerShell from that folder.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
uv run python -m scripts.study_current_axial
uv run python -m scripts.summarize_current_axial
uv run python -m scripts.plot_current_axial
```

The reference uses configs/reference_430K.json. The driver extends the end
time to 300 s and saves 81 equally spaced states. The mesh is 128 cells for
all cases and 256 for both and heat. Cases are run sequentially. Files in
results/current_axial are replaced when rerun.

| Case | Axial species dispersion | Axial thermal conductivity |
| --- | --- | --- |
| both | Edwards–Richardson | full Specchia |
| heat | off | full Specchia |
| zero | off | zero |
| mass_only | Edwards–Richardson | zero |
| base | off | static Specchia term |
| mass | Edwards–Richardson | static Specchia term |

All active coefficients use local fields. The diffusive species flux also
carries species enthalpy. Removing mass dispersion removes that energy flux.
The zero-heat cases disable the Fourier flux only. Axial advection, pellet
transport, reaction, cooling and the configured boundary conditions remain
active. The fixed-molar-flow inlet prescribes the total feed.

summary.csv records BDF solve time, reported function evaluations, Jacobian
evaluations and LU factorizations, and final temperature and conversion.
Timing excludes model construction, sparsity assembly and postprocessing.
One solve per case gives an indicative wall time. The switches bypass the
disabled coefficient calculation for zero conductivity and zero mass
dispersion, while shared flux assembly and property evaluation still run.
The static-only case still evaluates the pair of thermal coefficients.
The transient outlet conversion is a boundary flow deficit and includes
inventory changes during startup. differences.csv compares cases with the full
model at matching mesh and time. Maximum transient differences are over the
saved outputs. Numerical sensitivity here is relative to the full model at
this operating point and does not establish experimental accuracy.

## Interpretation

At 128 cells, keeping both terms is justified for the hotspot and the startup
trajectory. Removing both changes final conversion by only −0.0075 percentage
points and peak temperature by +1.23 K, but shifts the peak downstream by
5.86 mm. At the same position the final profiles differ by up to 34.91 K.
Over the sampled startup the largest local difference is +65.76 K at 45 s
and z = 0.14551 m (both off minus full). With full heat transport, removing
species dispersion raises the peak by 9.46 K. With mass dispersion enabled,
removing the full Fourier term lowers it by 8.12 K. Keeping static conduction
alone recovers 0.87 K of this peak difference. The two effects partly offset
when both are removed.

The full model took 85.3 s and both-off took 113.0 s on this machine.
BDF reported 464 versus 605 LU factorizations. Runtime differences combine
per-evaluation cost and solver workload. A single timing per case does not
establish a universal speed ranking. The results apply to this particular
1D reference case and fixed grid. Upwind advection introduces numerical
diffusion even in the both-off case.
