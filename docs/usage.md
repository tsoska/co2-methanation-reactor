# Running simulations and studies

Run commands from the repository root after `uv sync --locked`. Use `uv run python run_project.py --help` for the current CLI. Keep generated outputs under `results/` to avoid committing temporary and large result files.

## Main model configurations

| Configuration | Purpose |
|---|---|
| `example_1d.json`, `example_2d.json` | Small interface demonstrations |
| `reference_430K.json` | 1D local-property reference, Edwards–Richardson option |
| `reference_430K_wakao.json` | Longer 1D reference with a specified gas–solid exchange coefficient for the separate thermal comparison |
| `koschany_1d.json`, `koschany_2d.json` | Transient pseudo-homogeneous cases |
| `bremer2020_*`, `bremer_radial_*` | Simplified literature-inspired screening inputs |

The JSON files are the source of numerical case parameters. Do not assume all configurations share the same dimensions, coefficients or duration. `reactor`, `feed`, `cooling`, `pellet`, `thermal`, `kinetics`, `boundary`, `time` and `output` configure the relevant model. The 2D model also requires `transport`; `Nr=1` selects the 1D geometry in its own workflow. Compatibility fields such as pellet `shells` and gas–solid mass-transfer coefficient are inactive in the pseudo-homogeneous integral-Thiele workflows. The initial solid temperature field must equal the inlet temperature for the common-temperature models.

```bash
uv run python run_project.py simulate-1d --config configs/reference_430K.json --output-dir results/reference_1d
uv run python run_project.py simulate-2d --config configs/koschany_2d.json --output-dir results/reference_2d
uv run python run_project.py study-1d --config configs/axial_1d.json
uv run python -m src.workflows.ignition_scan --help
uv run python -m src.workflows.pressure_cases --help
uv run python -m src.workflows.flow_cases --help
uv run python -m src.workflows.feed_temperature_cases --help
uv run python -m scripts.run_radial_mesh_study --help
```

`simulate-1d` accepts a previous NPZ with `--restart`; the mesh must match. Use a new output directory to preserve the source solution. `--coolant-K` overrides the coolant temperature for single-case runs. The older `simulate` and `study` commands address the earlier heterogeneous workflows, not the main pseudo-homogeneous ones.

## Two-temperature exploratory comparison

The following sequence uses the same 300 s configuration for both thermal models. It is computationally more expensive than the quick-start examples.

```bash
uv run python run_project.py simulate-1d --config configs/reference_430K_wakao.json --output-dir results/comparison_430K
uv run python -m scripts.compare_thermal_1d --config configs/reference_430K_wakao.json --output results/comparison_430K/heterogeneous_430K.npz
uv run python -m scripts.plot_thermal_comparison_1d
```

The full 300 s thermal comparison has not been repeated for the current revision.

## Matched dimensional comparison

The default 1D conductivity is Specchia; the 2D conductivity is scaled by the local gas conductivity ratio. The matched comparison script selects `scaled` for both axial conductivity and species dispersion and applies identical axial reference coefficients from the manifest. The current manifest disables both axial transport terms; radial transport and the distinct wall closures are retained. Local gas properties are not frozen. A short interface check can be run with:

```bash
uv run python -m scripts.run_comparison_1d_2d --case reference --smoke --no-plots
```

Existing output is not overwritten unless `--overwrite` is specified. Earlier comparison results should be recomputed before being used as matched-closure evidence. For a nonzero axial transport comparison, set both axial reference coefficients in the manifest. The 1D JSON can also explicitly select `axial_thermal_conductivity_model` (`specchia` or `scaled`) and define the two axial coefficients in a `transport` object. See [model formulation](model.md).

## Output and reproducibility

The transient main workflows write NPZ arrays, JSON summaries, Excel numeric histories/profiles and PNG plots. Each JSON summary includes the resolved configuration and runtime diagnostics. NPZ files can be read using `numpy.load(path, allow_pickle=False)`. For comparisons, preserve the case input, software version, grid, integration settings, and transport closures. Use independent convergence checks before drawing physical conclusions.

## Where to change the single-temperature models

| Change | Module |
|---|---|
| Select the active dimension and resolve its configuration profile | `src/workflows/pseudohomogeneous.py` |
| Change shared configuration checks, initial composition or reaction sources | `src/workflows/pseudohomogeneous_common.py` |
| Change integration coordinates, Jacobian options or time stepping | `src/pseudohomogeneous/integration.py` |
| Add a derived quantity or check a mass or energy balance | `src/pseudohomogeneous/diagnostics.py` |
| Change the NPZ, JSON or workbook export | `src/pseudohomogeneous/outputs.py` |
| Edit the figures produced by a single simulation | `src/pseudohomogeneous/plots.py` |

Run the 430 K Edwards–Richardson reference case with:

```powershell
uv run python run_project.py simulate-1d --config configs/reference_430K.json --output-dir results/specchia_edwards
```
