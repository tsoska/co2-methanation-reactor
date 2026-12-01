# Patch 8 — 2D transient gas–solid external-film mass transfer (optional)

**Prerequisite:** Patches 1–7 installed. This ZIP intentionally contains only added/changed files.

## Installation (PowerShell)

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage8_patch.zip -DestinationPath . -Force
uv run python -m unittest discover -s tests -p "test_transient*.py" -v
uv run python run_transient_stage8.py
```

Expected: `Ran 55 tests` and `OK`, and `results/transient_stage8_film_comparison.npz` plus `.json`.

## New settings

```python
cfg = FullChemistry2DConfig.from_flat(
    ...,
    solver_type="transient_mol",
    flow_model="ergun_eos",
    energy_model="two_temperature",
    mass_transfer_model="film",           # or "none" (default; Stage 7 behavior)
    gas_solid_mass_transfer_m_s=0.002,     # illustrative prescribed k_m [m/s]
)
```

`mass_transfer_model="film"` currently requires `energy_model="two_temperature"`.

## Mathematical closure

For a spherical catalyst-pellet equivalent external area per bed volume:

    a_s = 6 (1-eps_b)/d_p   [m2 per m3 of bed]
    k_m a_s                  [1/s]

At each spatial cell and every RHS evaluation, one scalar algebraic reaction extent
`r` [mol/(m3 catalyst s)] is computed, with bulk composition C_b, surface
composition C_s, and stoichiometry nu:

    S_i = (1-eps_b) nu_i r
    S_i = k_m a_s (C_s,i - C_b,i) + x_b,i sum_j S_j

Hence

    C_s,i = C_b,i + [(1-eps_b)/(k_m a_s)] (nu_i - x_b,i sum_j nu_j) r

The second term on the right-hand side of the film flux is a simplified **Stefan / net-molar-flux correction**. It guarantees Σ C_s,i = Σ C_b,i, consistent with constant total concentration across the film. All species use the same `k_m`. The scalar equation `r = kinetics(C_s,T_s,P)` is solved with a physically feasible nonnegative C_s interval using Brent's method. The resulting bed species source is `S_i`. Forward and reverse reaction directions are supported.

This is a **quasi-steady external film**, not a pellet diffusion PDE or a full Maxwell–Stefan transport model. The film is treated as isothermal at gas temperature for pressure/concentration consistency, while kinetics uses solid temperature; energetic interface transport remains the simplified Stage-7 description. Intraparticle diffusion, heat gradients inside pellets, dispersion coefficient dependence on local conditions, and experimental validation are pending.

## Verified results in included smoke experiment

Conditions: Nz=8, Nr=4, 0.05 s, T_in=550 K, `Ftot0=0.2 mol/s`, cooling at 500 K, `h_wall=350 W/m2/K`. Film k_m is **assumed**, not measured or derived from a Sherwood correlation.

- Gas T_max, Stage 7 (no film): 551.071329 K
- Gas T_max, Stage 8 (film): 551.034105 K
- Solid T_max, no film / film: 550.431510 K / 550.416286 K
- Maximum local reaction rate, no film / film: 31.71761 / 30.62532 mol/m3 catalyst/s
- Minimum CO2 surface/bulk concentration ratio: 0.963851
- Final axial outlet-cell pressure: ~19.40969 bar
- Instantaneous global species residual ~1e-19 mol/s, energy residual ~0 W, limited by rounding.

These results do **not** establish spatial grid independence or physical predictive validity. Since the local maxima can occur at different cells, do not infer local gas-solid T difference by subtracting T_g,max and T_s,max; use max(abs(T_s-T_g)).

## Changed / added files

- `src/models/reactor_2d/numerics_config.py`: two new settings.
- `src/models/reactor_2d/config_defaults.py`: defaults unchanged in behavior (`mass_transfer_model="none"`).
- `src/models/reactor_2d/solvers/transient/_mass_transfer.py`: physically feasible scalar film closure.
- `src/models/reactor_2d/solvers/transient/_two_temperature_rhs.py`: optional surface reaction rates.
- `src/models/reactor_2d/solvers/transient/_two_temperature_solver.py`: final surface concentration fields in result.
- `src/models/reactor_2d/solvers/transient/solver.py`: optional field `final_surface_concentration_mol_m3`.
- `tests/test_transient_film_transfer.py`: 7 tests.
- `run_transient_stage8.py`: baseline vs film comparison, output `.npz/.json`.
- `PATCH_README_STAGE8.md`: this guide.

## Next milestone

Introduce intrapellet diffusion by a radial pellet PDE or carefully defined Thiele/effectiveness model, with checks against analytic first-order sphere solutions, and optionally obtain k_m from a Sherwood correlation. Only after that should sensitivity to pellet diameter and intrapellet mass-transfer limitations be interpreted quantitatively.
