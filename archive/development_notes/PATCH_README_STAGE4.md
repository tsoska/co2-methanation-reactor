# Patch 4 — True transient coupled EOS/Ergun closure (research prototype)

This ZIP contains only changed/new files and should be extracted **on top of Stage 1 + 2 + 3**. Existing steady-state solvers and existing default frozen transient runs remain available.

## New model selection

```python
config = FullChemistry2DConfig.from_flat(
    solver_type="transient_mol",
    algorithm_mode="normal",
    flow_model="ergun_eos",            # NEW
    outlet_pressure_Pa=None,           # NEW: inferred from target Ftot0, if feasible
    Nz=8, Nr=4, reaction_enabled=True,
    t_end_s=0.05, n_time_outputs=6,
)
```

- `flow_model="frozen"` (default) preserves Stage 2/3 behavior and previous tests.
- `flow_model="ergun_eos"`: gas pressure at every FVM cell is **defined** from `p(z,r,t) = RT ΣC_i`. Axial pressure is r-area-averaged; superficial axial velocities are obtained from local Ergun friction at FVM axial faces.
- Conservative species equations contain **gas accumulation** `eps*dC_i/dt` and use face-specific advective fluxes `u_face * C_i,upwind`.
- For Ergun mode, a boundary-pressure pair is imposed: inlet reservoir `P_in` from reactor parameters and outlet reservoir `P_out` from `outlet_pressure_Pa` or the *isothermal, constant-composition Ergun estimate* inferred from `Ftot0`.
- `Ftot0` is **not** enforced at the inlet during the time evolution: when `outlet_pressure_Pa=None`, it only determines the initial target flow and therefore the **outlet reservoir pressure**. Actual inlet and outlet flows evolve.
- The inlet step experiment from Stage 3 still works, but the pressure-driven feed is not a prescribed constant inlet molar flow.
- Reaction rates receive **axial pressure** at their layer rather than a single constant inlet pressure.

## Limitations (important)

1. **This is not a full Navier–Stokes solution.** Ergun momentum is algebraic/quasi-steady; inertia, radial momentum, gas–solid slip, and spatially varying viscosity are neglected.
2. **Not a complete compressible energy equation.** Gas/bed heat capacities in the energy equation remain frozen at inlet conditions; the Stage 4 sensible-temperature equation does not include pressure work, compressibility work, or full enthalpy accumulation. Therefore strongly nonisothermal/reactive results are for early solver verification only.
3. Velocity is uniform in r at each face; pressure used for momentum is radial-average. Temperature-dependent local EOS pressure may vary across r. Check `max_radial_pressure_spread_relative_by_time`, which exposes this approximate reduction.
4. The EOS mismatch returned in previous runs is `0` in the new mode by construction (`p=RTC_total`) and is **not an independent EOS verification**.
5. Use a small grid (e.g., `Nz=8, Nr=4`) for these tests; a production-size coupled BDF system will need further solver/Jacobian/preconditioning work.
6. The default `Ftot0=2 mol/s` with `L=2m`, `D=25mm`, `P_in=20bar` cannot produce a positive outlet pressure under the isothermal Ergun estimate. The new mode explicitly raises `ValueError` instead of silently proceeding. The stage-4 example uses `Ftot0=0.2 mol/s`.

## Files

- `src/models/reactor_2d/numerics_config.py`
- `src/models/reactor_2d/config_defaults.py`
- `src/models/reactor_2d/solvers/transient/_rhs.py`
- `src/models/reactor_2d/solvers/transient/_flow.py` (new)
- `src/models/reactor_2d/solvers/transient/_ergun_rhs.py` (new)
- `src/models/reactor_2d/solvers/transient/solver.py`
- `tests/test_transient_ergun_eos.py` (new)
- `run_transient_stage4.py` (new)
- `PATCH_README_STAGE4.md` (new)

## Install and test (Windows PowerShell)

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage4_patch.zip -DestinationPath . -Force
uv run python -m unittest discover -s tests -p "test_transient*.py" -v
uv run python run_transient_stage4.py
```

Expected: 23 tests, `OK`. The sample run writes `results/transient_stage4_ergun_eos.npz`. Numbers will vary slightly across SciPy versions.

## Mathematical overview

For each species:

`eps ∂C_i/∂t = - ∂(u C_i)/∂z + eps ∇·(D_i∇C_i) + (1-eps) ν_i r_cat`

`P_cell = R T Σ_i C_i`, `P_z = area_average(P_cell)`.

`-ΔP/Δz = a u + b ρ u |u|` where

`a = 150 (1-eps)^2 μ /(d_p^2 eps^3)`, `b = 1.75 (1-eps)/(d_p eps^3)`.

`u_face` is solved algebraically (the quadratic formula in stable rationalised form), and inserted into the conservative species flux. With no reaction and no wall heat transfer, the scheme conserves each species over the full domain up to boundary fluxes.

## Next target

Verify dynamic mass fluxes against independent benchmarks and energy consistency. Then improve the reactive/nonisothermal gas energy equation and the momentum model *before* claiming predictive quantitative behavior or introducing gas–solid heterogeneity/DDM.
