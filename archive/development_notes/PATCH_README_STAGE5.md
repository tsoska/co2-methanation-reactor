# Patch 5 — Transient energy: variable NASA cp and conservative internal energy

**Install after Patches 1–4.** The existing steady-state solvers and the Stage 2/3/4 `energy_model="legacy"` path are kept. This patch adds an optional, more thermodynamically consistent energy equation to the quasi-steady EOS/Ergun flow model, **not** a fully validated compressible reactor simulation.

## Usage

```python
cfg = FullChemistry2DConfig.from_flat(
    solver_type="transient_mol", algorithm_mode="normal",
    flow_model="ergun_eos", energy_model="enthalpy",
    Nz=8, Nr=4, reaction_enabled=True,
    t_start_s=0, t_end_s=0.05, n_time_outputs=6,
)
```

`energy_model="legacy"` remains the default to preserve earlier results. `energy_model="enthalpy"` currently **requires** `flow_model="ergun_eos"`; `energy_model="enthalpy"` with `flow_model="frozen"` raises a `ValueError` intentionally.

## Physics

Species: `eps dC_i/dt = -div(N_i) + S_i`, with FVM species flux `N_i = u C_i_upwind - eps D_i grad C_i` (positive axial/radial faces), and `S_i = (1-eps) nu_i rate`.

Gas + catalyst *internal-energy density*:

`U = eps sum_i[ C_i (h_i(T) - R*T) ] + (1-eps) rho_s cp_s T` (the solid enthalpy reference is arbitrary for constant cp_s).

Energy:

`dU/dt = -div[sum_i h_i(T_face) N_i - lambda_eff grad(T)] + q_wall`.

`h_i(T)` includes formation enthalpies from the existing NASA polynomials. Both advective **and diffusive** species molar fluxes carry their corresponding enthalpy. Thermal conduction is included. The reaction heat is handled by chemical energy in `U` and species sources, so **do not add** `(-Delta H_R)*rate` separately in this option.

The local temperature derivative is obtained by solving the `dU/dt` identity using local species derivatives and effective heat capacity `eps sum(C_i * (cp_i-R)) + (1-eps)rho_s cp_s`. This captures ideal-gas pressure-work effects in the reduced open-flow balance via species enthalpy fluxes. **It does not solve full compressible Navier–Stokes**, kinetic energy, fluid inertia, radial momentum, independently varying solid temperature or an evolving coolant. Catalyst cp, species diffusivities, thermal conductivity and gas viscosity in Ergun are still fixed; gas cp varies with local T and composition. Radial EOS pressure spread remains an approximation diagnostic.

## Install / check

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage5_patch.zip -DestinationPath . -Force
uv run python -m unittest discover -s tests -p "test_transient*.py" -v
uv run python run_transient_stage5.py
```

Expected after the patch: **31 tests, OK**. Script writes `results/transient_stage5_energy_comparison.npz`.

## Smoke-test baseline

`Nz=8, Nr=4, t_end=0.05s, Ftot0=0.2 mol/s, T_wall=500K, h_wall=350 W/(m2K)`:

- Legacy final max T ≈ 550.441815 K, min T ≈ 549.993676 K.
- New enthalpy final max T ≈ 550.441830 K, min T ≈ 549.992028 K.
- Final max absolute pointwise temperature difference ≈ 0.003852 K.
- Radial EOS pressure spread diagnostic ≈ 4.2e-4 (nonzero when wall cooling develops gradients).

These are numerical smoke-test values, **not experimental validation**. Results can differ slightly across SciPy/NumPy versions.

## Verification scope

New tests compare `dh_i/dT` to NASA `cp_i`, check closed adiabatic reaction *internal-energy conservation*, closed radial diffusion energy conservation, wall heat loss consistency, BDF integration and inlet-step restart. They do **not** establish physical predictive accuracy of EOS/Ergun or convergence on production meshes.

## Next step

Before moving to the heterogeneous two-temperature gas/solid model, independently compare time-evolving species/energy budgets at output times, run a grid/time tolerance refinement study, and examine cooled-wall radial pressure spread and possible inadequacy of the uniform-r axial velocity closure.
