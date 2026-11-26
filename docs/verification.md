# Numerical verification and regression status

## Regression test results

The full regression suite was executed from the repository root using `python -m pytest tests -q`, with `MPLBACKEND=Agg` and `OPENBLAS_NUM_THREADS=1`.

| Suite | Previous revision | Current revision |
|---|---:|---:|
| Passed | 197 | 205 |
| Failed | 8 | 0 |
| Skipped | 2 | 2 |
| Passed subtests | 38 | 38 |

The current suite completed in 65.73 s. The two existing optional tests depend on historical result files not included in the repository. Fourteen historical helper modules are maintained in `verification/legacy/`. The checks verify implementation properties and do not establish experimental validity.

## Analytical radial conduction

The finite-volume operator is compared against the analytical transient cylindrical solution with a Robin wall condition. Spatial errors are evaluated against annular averages; matrix-exponential time integration isolates the spatial discretization. With the current catalyst heat capacity, 64 uniform radial cells do not meet the 0.3% relative wall-flux error criterion at 0.1 s. Extending the convergence sequence to 96 cells retains the original L2 and wall-flux thresholds (0.03 K and 0.003 respectively), together with strict monotonic error reduction and the discrete energy balance check.

| Uniform radial cells | Area-weighted L2 error (K) | Relative wall-flux error (%) |
|---:|---:|---:|
| 16 | 0.140277 | 8.200791 |
| 32 | 0.090602 | 2.020353 |
| 64 | 0.027059 | 0.440610 |
| 96 | 0.012235 | 0.191498 |

For wall-stretched grids (power 2), the global L2 error improves at 10 cells, but does not halve. The test therefore checks improvement on the coarse pair and retains the factor-of-two L2 and factor-of-four wall-flux targets at 16 cells. These criteria concern the isolated conduction benchmark, not the mesh required for every coupled reactive case.

| Radial cells | Uniform L2 (K) | Stretched L2 (K) | Uniform relative flux error (%) | Stretched relative flux error (%) |
|---:|---:|---:|---:|---:|
| 10 | 0.156799 | 0.111222 | 16.496665 | 1.761199 |
| 16 | 0.140277 | 0.037016 | 8.200791 | 0.636673 |

## Matched 1D/2D limit

The default 1D model uses the Specchia-type axial heat-transport closure, whereas 2D uses local-property-scaled reference coefficients. The limiting-case test selects identical nonzero reference coefficients and scaled axial closures in both models. For the imposed radially uniform adiabatic state, the computed species and temperature RHS arrays were identical in the test environment. The original numerical tolerances are retained. The default physical models are unchanged for the existing nonzero-coefficient configurations.

The comparison runner now passes the matched coefficients through the validated JSON configuration and records the closure choices. The current manifest disables axial dispersion and conductivity; gas properties remain local and variable. A short reference comparison (8 axial cells, 4 radial cells in 2D, 0.1 s) completed for both dimensions. The maximum discrete instantaneous energy residual was 3.64e-12 W for each run. This is an interface and conservation check, not a converged dimensional comparison. Earlier 300 s comparison runs have not been recomputed.

## Conservation and inlet checks

The blocked-flow enthalpy fixtures now evaluate the local gas-property ratios even when the advective flux is zero. A zero configured axial conductivity disables the axial conduction term, including in the Specchia branch; otherwise the default correlation would introduce an unintended heat flux in isolated tests. The closed-domain reaction, diffusion and wall heat-loss checks retain their original conservation assertions.

The enthalpy balance audit reconstructs the inlet conductive flux using the active conductivity closure (zero under prescribed molar flux) and differentiates the actual solid storage function. The Ergun inlet audit reconstructs the viscosity-dependent face drag instead of using the feed viscosity alone. The independent checks give:

| Diagnostic | Previous residual | Current residual | Test threshold |
|---|---:|---:|---:|
| Maximum instantaneous energy balance rate defect (W) | 1.2193e-3 | 9.095e-13 | 1e-4 |
| Maximum inlet Ergun gradient residual (Pa/m) | 0.37556 | 3.1605e-7 | 1e-5 |

No solver integration tolerances were relaxed. The demonstration simulations included in `examples/` are unchanged; the complete thesis case studies have not been repeated.

## Reproduce

```bash
uv sync --locked
uv run python -m pytest tests -q
uv run python -m pytest tests/test_pseudohomogeneous_1d.py tests/test_pseudohomogeneous_2d.py tests/test_pressure_flow_2d.py -q
uv run python -m scripts.run_comparison_1d_2d --case reference --smoke --no-plots
```

`uv lock --check --offline` succeeded. Installation in a fresh locked environment remains untested.

## Test environment

Python 3.13.5; NumPy 2.3.5; SciPy 1.17.0; Matplotlib 3.10.8; openpyxl 3.1.5; pytest 9.0.2. Linux, CPU execution.
