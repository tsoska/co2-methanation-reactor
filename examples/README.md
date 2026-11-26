# Reproducible demonstration cases

These short transient simulations demonstrate the numerical workflows and output formats. They are distinct from the thesis case studies and do not constitute a matched dimensional comparison, grid-convergence study or steady-state solution.

| Quantity | 1D demonstration | 2D demonstration |
|---|---:|---:|
| Axial × radial cells | 32 × 1 | 12 × 4 |
| Final time (s) | 20 | 1 |
| Maximum temperature at final time (K) | 608.4514 | 581.0586 |
| Final inlet–outlet CO₂ deficit (%) | 44.1233 | 40.7556 |
| Maximum discrete instantaneous mass residual (kg/s) | 5.42e-20 | 5.76e-20 |
| Maximum discrete instantaneous energy residual (W) | 2.27e-13 | 2.27e-13 |

During transient operation the CO₂ boundary deficit includes the inventory term. These instantaneous residuals are internal discrete balance checks, not estimates of discretization error or experimental validity.

Reproduce from the repository root:

```bash
uv run python run_project.py simulate-1d --config configs/example_1d.json
uv run python run_project.py simulate-2d --config configs/example_2d.json
```

Each example directory contains the input JSON, the resolved run summary, NPZ numerical arrays, Excel output and figures. The generated `results/` directory remains ignored by Git. The tests and demonstrations were executed using the Python environment documented for the regression run, rather than a newly synchronized locked environment; versions are recorded in [verification status](../docs/verification.md).
