# Patch 8.1 — Two-temperature reaction-energy allocation audit

**Install on Patch 8. Do not install Patch 9 first.** This patch does not claim complete thermodynamic validation.

## Why
The Patch-8 two-temperature model used species *internal-energy* transfer at the catalyst interface (`u_i(T_g) S_i`). For a reacting Ergun/EOS flow with gas mole-number contraction, the gas-temperature equation then has an unbalanced +RT(-div(N_total)) term, causing elevated gas temperature. We implement a **selectable alternative** based on species *enthalpy* at the solid interface (`h_i(T_s) S_i`), as a **model-form sensitivity/limiting-case test**, while preserving the old model for reproducibility.

### Definitions (sources S_i in mol/m³-bed/s)
Both cases use the same conservative gas internal energy inventory `U_g = eps * sum(C_i * u_i(T_g))` with `u_i=h_i-RT_g`, the same face species fluxes, and same gas/solid heat exchange `H(T_s-T_g)`:

- `reaction_energy_split="internal"` (default, backward compatibility): gas chemical energy `Q_g=Σu_i(T_g) S_i` and solid `Q_s=-Q_g`.
- `reaction_energy_split="enthalpy"`: gas chemical energy `Q_g=Σh_i(T_s) S_i` and solid `Q_s=-Q_g`.

At `T_s=T_g`, the difference in gas source is

`Q_g(enthalpy) - Q_g(internal) = R*T_g*ΣS_i`.

Sabatier reaction reduces total moles (`ΣS_i < 0`). The new term offsets apparent gas heating from molar-flow contraction in the **stationary reactive open-bed limit**. An independent manufactured steady-species-flux test checks this identity.

The `enthalpy` alternative is a **closure assumption** for the chemical enthalpy transported across a gas/catalyst surface. The idealized *closed, rigid, nonflowing* batch case responds differently: it may initially cool the gas because changing gas inventories and the assumed interphase enthalpy allocation differ from internal-energy-only transfer. One should not use that closed test to assert `dT_g/dt=0` for all formulations. Further derivation is needed to verify the interfacial pressure/volume work and full compressible thermodynamics. **Neither model is experimentally validated yet.**

## How to run (Windows PowerShell)

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage8_1_patch.zip -DestinationPath . -Force
uv run python -m unittest discover -s tests -p "test_transient*.py" -v
uv run python run_energy_split_patch81.py
```

Expected tests on the supplied Patch-8 base: `Ran 62 tests`, `OK`. The script compares five cases (legacy and enthalpy Ergun/EOS; enthalpy fixed flow; closed enthalpy; nonreacting enthalpy) at `t_end=0.05 s`, `Nz=8, Nr=4`, film disabled. It saves:
- `results/patch81_energy_split_comparison.json`
- `results/patch81_energy_split_comparison.npz`

### Local reference results (8x4, t=0.05s, illustrative parameters)

| Case | Tg max [K] | Ts max [K] | min(Ts − Tg) [K] |
|---|---:|---:|---:|
| Ergun/EOS, internal (legacy) | 551.071329 | 550.431510 | −0.911407 |
| Ergun/EOS, enthalpy interface | 550.123071 | 550.448177 | +0.026309 |
| Fixed velocity, enthalpy interface | 549.438401 | 550.439804 | +0.702616 |
| Closed adiabatic, enthalpy interface | 549.050563 | 550.436926 | +1.377093 |
| Nonreacting Ergun/EOS, enthalpy interface | 550.000271 | 550.000006 | −0.000265 |

The closed model has a significant gas cooling: this is **not** automatically a physical closed-reactor prediction! It is a warning that transfer assumptions are model-dependent. Both splits still close discrete total-energy and species budgets (~1e-12 W in the simple cases) because source terms are strictly opposite.

## Implementation files
- `src/models/reactor_2d/numerics_config.py` — `reaction_energy_split` field, default `internal`.
- `src/models/reactor_2d/config_defaults.py` — flat configuration field.
- `src/models/reactor_2d/solvers/transient/_two_temperature_rhs.py` — selectable source, explicit diagnostics.
- `tests/test_transient_energy_split81.py` — seven tests: invalid config, backward compatibility, interfacial enthalpy identity, manufactured local steady reactive limit, `Δh−Δu=R T Δn`, conservation with/without film, BDF integration.
- `run_energy_split_patch81.py` — reproducible comparative audit.

## Important: what is still missing
1. Derivation of the gas/solid interfacial enthalpy source and pressure-volume work for a dynamically compressible porous flow with mass transfer and species production. `ErgunEOSFlow` is algebraic, not a momentum or full thermodynamic equation.
2. Physical heat-transfer property correlations; catalyst pellet energy model; spatial/time convergence on fine grids; experimental validation.
3. A *truly closed* catalytic reactor needs specially justified boundary and interfacial energy modeling, not an uncritical reuse of open-flow transfer terms.

**Keep Patch 9 uninstalled** until the physical closure is documented and either validated or restricted to a well-defined regime. The diagnostic optional `enthalpy` setting is not proof of universal correctness simply because `Ts>Tg`.
