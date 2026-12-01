# Consolidated Code Structure, Outputs, and Extension Guide

This file is the implementation-oriented map of the repository: package responsibilities, output organization, and extension strategy.

---

## 1) Code Structure by Responsibility

### 1.1 `src/main/`

Workflow orchestration and launch integration:

- run-target dispatch,
- scenario loading,
- 1D/2D execution wiring,
- artifact gating and metadata writing.

### 1.2 `src/models/reactor_2d/`

2D full-chemistry model stack:

- top-level model object and configuration,
- PDE assembly helpers,
- axial marcher and solver-specific paths,
- diagnostics and postprocessing.

### 1.3 `src/models/reactor_1d/`

1D full-chemistry stiff model and postprocess outputs.

### 1.4 `src/chemistry/`

Species catalog, thermochemistry, mixture properties, equilibrium relations, and methanation kinetics.

### 1.5 `src/physics/transport/`

Packed-bed geometry/transport utilities:

- Ergun pressure drop,
- wall-to-bed transfer correlations,
- effective transport terms used by 1D and 2D.

### 1.6 `src/numerics/`

Reusable numerics building blocks:

- radial grids/operators,
- floor/positivity handling,
- differentiation + Taylor tools,
- utility numerics wrappers.

### 1.7 `src/plotting/`

1D, 2D, comparison, and diagnostics plotting.

### 1.8 `src/logging_io/`

Result-path manifest, CSV/JSON writers, and run-logger setup.

---

## 2) Output Organization (Current Effective Layout)

Primary run root:

- `results/<run-folder>/...`

Key subtrees include:

- `2d/` (fields, axial profiles, diagnostics),
- `1d/` (axial profiles, species plots),
- `comparison/` (2D-vs-1D and smoothing-mode comparisons),
- `errors/` (numerical diagnostics),
- `metadata/`,
- `logs/`.

Folder creation is lazy and empty folders are pruned post-run.

---

## 3) Artifact Gating

Artifact generation is controlled by explicit keys in `OutputConfig.requested_outputs`.

This gives three important properties:

- reproducibility (declared artifact intent),
- lighter runs (skip unneeded outputs),
- cleaner result trees.

---

## 4) Plot Scaling and Readability Notes

2D contour plotting supports radial stretching for visibility.

Important behavior:

- plotting can intentionally display scaled radial coordinate rather than physical meters,
- axis labels should reflect scaled display state.

This is visualization-only and does not alter model physics.

---

## 5) Recommended Naming and Metadata Discipline

For machine-readable outputs, use structured filename patterns containing:

- model (`1d`, `2d`, comparison),
- quantity (temperature, conversion, etc.),
- view (field/axial/radial),
- discretization tags where relevant (`Nz`, `Nr`, mode),
- file type.

Metadata should capture:

- all physical settings,
- full numerics settings,
- selected outputs,
- solver statuses/messages,
- optional failed optional-comparison cases.

---

## 6) Extension Strategy

### 6.1 Add new outputs

1. Add a manifest path key.
2. Add writer/plot call guarded by `wants_output(...)`.
3. Add metadata inclusion.
4. Add scenario output group alias if widely used.

### 6.2 Add new solver diagnostics

1. Extend solver data capture structure.
2. Write CSV + optional plot under diagnostics/errors outputs.
3. Add metadata summary.
4. Keep backward-safe defaults.

### 6.3 Add new run target

1. Create condition/config module.
2. Register in `settings/run_selection.py` and launcher map.
3. Add optional run wrapper if needed.

---

## 7) Maintenance Rules of Thumb

- Keep physics equations and numerical assembly separated conceptually and by file.
- Keep output generation declarative and keyed.
- Keep logging informative but configurable.
- Prefer additive compatibility changes over breaking API changes.
- Validate with focused small runs before full workflow runs.

---

## 8) Consolidation Scope Note

This four-file folder supersedes the prior fragmented architecture/numerics/outputs markdown set and root-level planning/formulation markdowns for implementation reference and team handoff.
