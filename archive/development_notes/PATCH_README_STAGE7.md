# Stage 7 — First continuum heterogeneous two-temperature model

Applies **on top of Patches 1–6**. Steady and previous transient modes remain selectable. Stage 7 adds `energy_model="two_temperature"` requiring `flow_model="ergun_eos"`.

## What is solved

- Gas species `C_i(t,z,r)` on a 2D axisymmetric finite-volume mesh.
- Gas temperature `T_g(t,z,r)` (NASA gas internal energy, enthalpy transport by species fluxes).
- Solid catalyst temperature `T_s(t,z,r)` (separate heat capacity, conduction and wall cooling).
- Positive gas/solid transfer `H (T_s-T_g)` into gas, where `H=h_gs*a_gs` is a volumetric coefficient in W/(m³ of bed K).
- Reaction rate evaluated at catalyst temperature `T_s` while partial pressures come from the gas composition and quasi-steady Ergun/EOS pressure.
- Reaction internal-energy release assigned to the solid, **without double-counting reaction heat**: `Q_s=-sum_i u_i(T_g)*S_i`, `Q_g=+sum_i u_i(T_g)*S_i`, with chemical source `S_i` in mol/(m³-bed s). This **assumes interfacial transfer of product/reactant species at gas temperature**. More realistic catalyst-surface enthalpy transfer will require additional interfacial physics.

**Boundaries/limitations:** The previous effective thermal conductivity and wall cooling are assigned to the solid phase. Inlet solid axial temperature is a provisional Dirichlet condition and the outlet is Neumann; no separate solid velocity or particle-resolved geometry is resolved. The closure **does not yet** include intrapellet diffusion, separate gas/solid mass transfer, variable transport coefficients, full compressible momentum or DDM. These are later tasks. Verification does not imply validation.

## Install (PowerShell)

From `C:\Users\georg\Downloads\methanation_reactor`, after saving ZIP in Downloads:

```powershell
Expand-Archive -Path ..\methanation_stage7_patch.zip -DestinationPath . -Force
uv run python -m unittest discover -s tests -p "test_transient*.py" -v
uv run python run_transient_stage7.py
```

Expected: **48 tests** with `OK` (provided the previous Patches 1–6 are already installed).

Output:

- `results/transient_stage7_two_temperature.npz`
- `results/transient_stage7_two_temperature.json`

The .npz includes gas and solid temperature histories, species concentration histories, pressure and superficial axial face velocity.

## Settings

Use `FullChemistry2DConfig.from_flat(...)` with:

```python
solver_type="transient_mol",
algorithm_mode="normal",
flow_model="ergun_eos",
energy_model="two_temperature",
gas_solid_heat_transfer_W_m3_K=1.0e5,
initial_solid_temperature_K=550.0,  # or None = initial gas T
```

The sample test uses **Ftot0=0.2 mol/s**, not the default 2 mol/s incompatible with positive outlet pressure in the simplified Ergun estimate for the current geometry.

## Numerical checks

- 48 regression/unit tests for stages 1–7.
- Local closed adiabatic reaction deposits energy into the solid and conserves gas+solid internal energy.
- Gas/solid exchange conserves energy and has correct signs.
- Instantaneous global FVM species/energy balances close to roundoff (independent face-flux audit).
- Very large interphase transfer recovers near thermal equilibrium and approaches the previous pseudo-homogeneous transient temperature.
- Prior verification limitations remain: the full reactor has not yet been demonstrated grid-independent; integrated balance defects depend on the time sampling of fluxes, separate from instantaneous FVM closure.
