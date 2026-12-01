# Patch 10M — Conservative FV restriction (offline comparison)

## Purpose

The Stage 10J reconstructed profiles for radial grids `3x10` and `3x12` are
very close, but interpolation can smooth steep near-wall gradients. Conversely,
Stage 10I's direct piecewise-constant comparison on the union of cell faces may
overstate differences between two valid FV approximations due to misaligned
cell boundaries. Patch 10M adds a third, FVM-consistent comparison.

For a coarse annular/axial control volume `I`, conservatively restrict the
fine solution, treating each fine value as the mean over its control volume:

    T_fine_on_coarse[I] = sum_J(volume(I intersect J) * T_fine[J]) / volume(I)

where `volume(I intersect J) = pi * axial_overlap * radial_overlap_in_r_squared`.
The restriction works even for **non-nested radially stretched meshes**.

Then compare native coarse-cell means against those restricted fine-cell means
with cylindrically volume-weighted `L1`, `L2` and coarse-cell `Linf` norms.

## Install

Copy the new files to your existing `methanation_reactor` folder, preserving
the `src/...` and `tests/...` directories. This patch adds files only; it does
not replace the solver or any existing Stage 10I/J scripts.

## Run with existing data (no reactor rerun)

From PowerShell, at the root of your reactor project, run **on one line**:

```powershell
uv run python run_transient_stage10m.py --inputs "results\radial_stretched\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" "results\radial_stretched_10_12\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" --output-dir "results\radial_restriction"
```

The paired `.json` files must remain next to both `.npz` files. It loads the
reactor-grid study in each; checks matching physical conditions and repeated
`3x10` fields; and compares `3x6 -> 3x8`, `3x8 -> 3x10` and `3x10 -> 3x12`.

Outputs:

- `results/radial_restriction/stage10m_restriction.json`: complete audit
- `results/radial_restriction/stage10m_restriction.csv`: one row per field/pair
- `results/radial_restriction/stage10m_restriction.png`: error trends

For just the latest pair, supply only the second `.npz` file. Existing
results that predate Stage 10L and lack saved `*_r_edges_m` are intentionally
rejected; the actual nonuniform FV faces cannot be guessed safely.

## Why all three diagnostics remain relevant

| Tool | What it compares | Main limitation |
|---|---|---|
| Stage 10I | Native piecewise-constant fields on common face partition | Can magnify face-misalignment differences |
| Stage 10J | Cell-centre-reconstructed smooth fields | Smooths gradients; edge extrapolation is not Robin wall state |
| **Stage 10M** | Coarse native FV means vs finer means conservatively projected onto coarse volumes | Hides subcell variations; cannot estimate exact continuum error |

Stage 10L's analytical Robin benchmark and physically meaningful quantities
(including wall heat flux, conversion, budgets, and near-wall profiles) remain
important independent checks. Stage 10M is a **spatial comparison at the saved
final physical time**, not a time convergence or kinetic validation study.

## Tests

```powershell
uv run python -m unittest tests.test_transient_stage10m -v
```
