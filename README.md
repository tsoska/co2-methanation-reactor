# Dynamic modelling of CO₂ methanation in packed-bed reactors

MSc thesis research | Naval Architecture and Marine Engineering, National Technical University of Athens (NTUA)

This repository contains Python models for investigating transient heat and mass transport, reaction kinetics and temperature non-uniformity in cooled catalytic packed beds. It includes a cross-section-averaged one-dimensional model and an axisymmetric two-dimensional model for the reversible Sabatier reaction:

$$\mathrm{CO_2 + 4H_2 \rightleftharpoons CH_4 + 2H_2O}$$

The principal quantities of interest are temperature evolution, local hot spots, outlet CO₂ deficit, pellet effectiveness and pressure drop. The code is under development; it is not an experimentally validated reactor design tool.

## Research scope

- Transient pseudo-homogeneous 1D and axisymmetric 2D models, with common gas/solid temperature in each cell.
- Conservative finite-volume balances for five gas species and energy, coupled with quasi-steady Ergun flow and ideal-gas thermodynamics.
- Reversible Koschany LHHW kinetics and an approximate integral-Thiele pellet effectiveness factor.
- Local gas properties, Edwards–Richardson axial species dispersion and Specchia axial thermal conductivity in both dimensions.
- Numerical verification, grid studies and a separate exploratory 1D two-temperature comparison.

The 2D workflow defaults to Edwards–Richardson and Specchia using the local axial velocity at each radius. Set either `axial_dispersion_model` or `axial_thermal_conductivity_model` to `scaled` to reproduce its former closure.

## Quick start

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

After extracting the ZIP, open PowerShell in the folder containing the extracted `methanation_reactor` directory:

```powershell
cd .\methanation_reactor
uv sync --locked
uv run python run_project.py reactor --config configs/reactor.json
```

Set `dimension` in `configs/reactor.json` to `"1d"` or `"2d"`. Shared inputs (including feed, kinetics and geometry) are specified once. The selected entry under `profiles` supplies the model-specific settings and overrides shared values by key. The supplied profiles reproduce the two original example cases, including their individual grids, transport closures, time settings and output paths. For a one-off selection, append `--dimension 2d`. Existing single-model JSON files also work with the `reactor` command.

The two example configurations deliberately use small grids and short integration intervals. They demonstrate the interface and output format, not grid-converged or steady-state results. Outputs are written under `results/`, which is ignored by Git.

Longer transient simulations:

```bash
uv run python run_project.py simulate-1d --config configs/reference_430K.json
uv run python run_project.py simulate-2d --config configs/koschany_2d.json
```

See [run guide](docs/usage.md) for the parameter studies, convergence workflows and two-temperature experiment. See [model formulation](docs/model.md) for equations, numerical methods, and limitations.

## Example results

The figures illustrate the transient temperature and composition fields of the axial and axisymmetric models. The two example cases have different grids, durations and thermal transport parameters; they must not be interpreted as a matched 1D–2D comparison.

| 1D transient: 32 cells, 20 s | 2D transient: 12 × 4 cells, 1 s |
|---|---|
| ![1D example](examples/1d/reactor_1d.png) | ![2D example](examples/2d/reactor_2d.png) |

Input configurations and output summaries are included alongside the [example data](examples/README.md).

## Verification status

```bash
uv run python -m pytest tests -q
```

The regression suite includes analytical pellet and cylindrical conduction checks, mass/energy balance tests, grid restriction, pressure-flow checks and limiting cases. The latest full regression run yielded 205 passed, 0 failed and 2 skipped tests. The skipped tests require optional historical result files. The verification methods, numerical results and limitations are documented in [verification status](docs/verification.md). The historical test fixtures needed by the suite are retained under `verification/legacy/`.

## Repository structure

| Path | Purpose |
|---|---|
| `src/` | Physical properties, kinetics, models, numerical operators and workflows |
| `configs/` | Reactor inputs, operating conditions and numerical settings |
| `scripts/` | Simulation, parametric study and analysis entry points |
| `tests/` | Automated regression and verification tests |
| `verification/` | Analytical benchmarks, conservative projection and historical regression fixtures |
| `settings/` | Additional workflow settings |
| `examples/` | Small reproducible simulation outputs |
| `archive/` | Historical scripts, development notes and the original transient README |
| `docs/` | Model, usage, verification and references |
| `reports/` | Four thesis progress reports (PDF) |
| `validation_sources/` | Notes on optional external benchmark data |

## Scientific context and limitations

The model uses simplified porous-medium flow and approximate pellet-scale transport, rather than resolving the pore geometry or momentum inertia. The current simulations assume negligible external mass-transfer resistance for the pseudo-homogeneous pathways. Catalyst deactivation is not part of the demonstrated workflows. Temperature-dependent transport parameters and kinetic extrapolation require further evaluation. Discrete conservation and numerical convergence do not establish experimental validity.

The Bremer-inspired configurations are transport-limit screening cases, not exact reproductions of the published model. This working copy retains the optional Zhang et al. (2020) data under `validation_sources/zhang2020/`. See [references and correlation provenance](docs/references.md).

## Project status

The research is ongoing. Public distribution is subject to supervisor approval, applicable authorship and AI-assistance disclosure requirements, and confirmation of third-party data permissions. No open-source license has been assigned.
