# Patch 10B — 2D transient + local spherical nonlinear pellet FVM

**Install after the Stage 10A ZIP** (itself based on compatible Patch 9/8.2). Do not overwrite these files afterward with an older patch.

## Scope

Adds `pellet_model="spherical_fvm"` to the physical-time 2D `two_temperature` Ergun–EOS model. The 2D BDF still evolves only gas-species concentrations and gas/solid continuum temperatures. **At every RHS evaluation and every reactor FVM cell**, a *steady, isothermal* spherical pore reaction/diffusion FVM BVP calculates the volume-averaged nonlinear methanation rate. This averaged rate is inserted in reactor species and energy balances.

`mass_transfer_model="none"`: fixed pellet surface compositions equal to gas bulk.

`mass_transfer_model="film"`: jointly solves spherical pellet FVM and external quasi-steady gas-film balances. The film and pellet see the same integrated extent: no arbitrary separate effectiveness-factor correction and no independent inconsistent film root.

**Keep `reaction_energy_split="donor_enthalpy"` for the current comparison** (still an unvalidated near-interface closure). Old `pellet_model="none"` and `"spherical_first_order"` modes remain available.

### Configuration

```python
pellet_model="spherical_fvm"
pellet_fvm_radial_cells=4  # start small; numerical convergence NOT established
pellet_effective_diffusivity_m2_s=1.0e-7
mass_transfer_model="film"  # or "none"
gas_solid_mass_transfer_m_s=0.002
flow_model="ergun_eos"
energy_model="two_temperature"
reaction_energy_split="donor_enthalpy"
```

### Installation (Windows PowerShell)

Download `methanation_stage10B_patch.zip` to `Downloads` and run:

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage10B_patch.zip -DestinationPath . -Force
uv run python -m unittest discover -s tests -p "test_transient*.py" -v
uv run python run_transient_stage10b.py
uv run python run_transient_stage10b.py --film
```

Both smoke runs intentionally use an extremely small **2×2 reactor FVM mesh, 4 pellet shells and a 0.0002 s interval** because the nested solves are computationally expensive. On a reference Linux environment with single-thread BLAS the two runs took approximately 25 s (no film) and 13 s (film). Your Windows runtimes may differ greatly.

### Expected smoke-run behavior

* Without film: max mean reaction rate ~27.479 mol/(m³ catalyst·s); minimum eta ~0.866.
* With film: max mean reaction rate ~26.666 mol/(m³ catalyst·s); minimum eta ~0.870 (eta is relative to the **surface intrinsic rate**, not to bulk intrinsic).
* Very small independent pellet species conservation and coupled film interfacial flux defects; reactor instantaneous species/energy balance tests.
* Outputs saved to `results/stage10b_pellet_only.npz/.json` or `results/stage10b_film_and_pellet.npz/.json`.
* In FVM mode `final_pellet_thiele_modulus` is **None**, because the Thiele surrogate is not used; `final_pellet_effectiveness_factor` contains FVM-computed eta. Also outputs `final_pellet_fvm_mean_rate_mol_m3cat_s`, `final_pellet_fvm_solver_nfev` (local optimizer function evaluations), and last-time pellet/film conservation defects.

### Scientific limitations and warnings

- The 2D transient is real physical time, but pellet pore profiles are **quasi-steady** at each reactor step: **no transient pore storage**, and no intra-pellet temperature equation / hot spots.
- Identical constant pore diffusivity for all species; simplified mixture-averaged Stefan correction, constant total pore concentration; not full Maxwell–Stefan, Dusty Gas, or multicomponent transport.
- Identical gas film mass-transfer coefficient, isothermal film, no separate adsorption, and no explicit gas/solid interfacial energy model beyond the Stage 8.2 `donor_enthalpy` hypothesis.
- The gas concentration used to define the pellet surface is at the *gas-bulk temperature*, while catalyst kinetics evaluates at the solid temperature: a **modeling approximation** rather than a solved interfacial EOS/heat-transfer problem.
- Ergun/EOS hydrodynamics remain quasi-steady, and the two-temperature pressure/energy closure is not experimentally validated.
- The 2×2/4-shell smoke tests are **not grid converged**, nor do they validate the physical model.
- Extremely expensive nested nonlinear solves are a major bottleneck. Do not increase the reactor grid substantially before profiling, caching/preconditioning and consistency convergence tests.
- Local nonconvergence raises a clear exception rather than substituting an unconverged rate.

The Stage 10A analytical first-order spherical benchmark and fully nonlinear fixed-surface comparison remain untouched and can still be run with `uv run python run_pellet_fvm_stage10.py`.
