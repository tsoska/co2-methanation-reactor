# Consolidated System Overview and Run Guide

This consolidated document set replaces the previous scattered markdown files and is organized into four large implementation-focused references.

This file provides the high-level orientation: what the project solves, how runs are configured, how workflow targets are launched, and where outputs appear.

---

## 1) Project Objective

The codebase solves full-chemistry CO2 methanation in packed-bed reactors with two core models:

- a 2D axisymmetric reactor model with radial resolution and axial integration,
- a 1D stiff plug-flow model used for direct comparison and validation.

Primary reaction basis:

$$
\mathrm{CO_2 + 4H_2 \rightleftharpoons CH_4 + 2H_2O}
$$

Key observables generated per run include temperature fields/profiles, pressure drop, conversion, selectivity, reaction rate, and diagnostics.

---

## 2) Run Entry and Target Selection

Default launch uses `run.bat`, which now only forwards arguments to
`run_project.py`.  Target dispatch is handled in `src/main/launcher.py`.

Target registry source of truth:

- `settings/run_selection.py`

Default target selection source of truth:

- `run_project.py` -> `DEFAULT_RUN_TARGET`

Available workflow targets:

- `default_workflow`
- `zhang2020_workflow`
- `fvm_sweep_workflow`

You can run:

```bat
run.bat
run.bat --list-targets
run.bat default
run.bat zhang2020
run.bat fvm_sweep
run.bat --target default_workflow
```

The short aliases are resolved in `run_project.py` as:
`default` -> `default_workflow`, `zhang2020` -> `zhang2020_workflow`, and
`fvm_sweep` -> `fvm_sweep_workflow`.

---

## 3) Primary Configuration Surface

Most users edit scenario files under `settings/conditions/`.

Main scenario examples:

- `settings/conditions/default_conditions.py`
- `settings/conditions/zhang2020_conditions.py`
- `settings/conditions/fvm_methods_comparison_conditions.py`

Core configuration dataclasses come from `src/main/workflow_config.py`.

Important blocks:

- inlet, geometry, cooling, kinetics,
- numerics (2D solver mode, tolerances, floors, logging knobs),
- output (requested outputs, plots, run folder names),
- optional source validation and Taylor study.

---

## 4) Workflow Execution Sequence

High-level run sequence in `src/main/workflow.py`:

1. Build run folder + logger + output path manifest.
2. Build physical reactor parameter object.
3. Run selected 2D case(s):
   - the selected algorithm mode chooses the actual solver implementation,
   - `cinf` routes to `cinf_*` solvers,
   - `hard` routes to normal solver implementations.
4. Run 1D case (if enabled).
5. Write requested CSV/plots/diagnostics only.
6. Write metadata JSON and logs.
7. Prune unused empty output folders.

---

## 5) Solver Modes and Practical Meaning

The 2D model supports:

- `method_of_lines`: ODE-style axial integration using radial operators and local reaction source terms.
- `coupled_layer`: layer-wise nonlinear solve per axial step.
- `global_fvm`: global nonlinear solve across the coupled 2D field.
- `cinf_method_of_lines`, `cinf_coupled_layer`, `cinf_global_fvm`: fixed-topology C∞ alternatives in `src/models/reactor_2d/cinf_solvers/`.

The 1D model is a stiff ODE solve (`BDF`, `Radau`, etc.) and shares chemistry/transport with 2D.

---

## 6) Logging Behavior

Live logs are available for:

- 2D `method_of_lines` progress,
- 2D `coupled_layer` progress,
- 2D `global_fvm` residual convergence,
- 1D progress.

The active knobs live in `NumericsConfig` and scenario files.

---

## 7) Output Philosophy

Outputs are explicit and opt-in through `OutputConfig.requested_outputs`.

Typical groups:

- 1D outputs,
- 2D outputs,
- comparison outputs,
- diagnostics outputs.

Result directories are created lazily and pruned to avoid dead folders.

---

## 8) Where to Read Next

- Equations and physical definitions: `02_EQUATIONS_AND_PHYSICAL_MODEL.md`
- Numerical discretization and solver details: `03_NUMERICAL_METHODS_AND_SOLVERS.md`
- File-by-file code structure, outputs, and extension strategy: `04_CODE_STRUCTURE_OUTPUTS_AND_EXTENSION_GUIDE.md`
