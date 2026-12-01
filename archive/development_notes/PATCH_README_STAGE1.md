# Stage 1: transient_mol scaffold (NOT a physical transient solver yet)

This ZIP contains ONLY added/modified files. It was generated from the exact
`methanation_reactor_source.zip` uploaded in this conversation, after normalizing
Windows ZIP backslashes to regular directory paths.

## Install in PowerShell (make backup first)

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Copy-Item . ..\methanation_reactor_backup_before_transient -Recurse
Expand-Archive -Path ..\methanation_stage1_patch.zip -DestinationPath . -Force
```

The patch contains a README at the root, numerics configuration changes,
`FullChemistry2DReactorModel.solve()` dispatch, a placeholder physical-time solver,
and a standard-library smoke test. It does NOT replace old steady solver modules.

## Smoke test (only verifies wiring)

```powershell
uv run python -m unittest discover -s tests -p test_transient_scaffold.py -v
```

Expected: 4 tests pass. Dispatch test deliberately expects `NotImplementedError`.
To preserve existing runs, do not change the current workflow target or the
settings default solver type yet.

## Why only the scaffold?

The existing method_of_lines solver is a *steady axial IVP*, integrating d()/dz;
it cannot be reused as a physical-time d()/dt solver. Before integrating, we
must implement the spatial FVM residual across z AND r, select meaningful
physical initial conditions, define the mass/energy accumulation coefficients,
and handle inlet/wall/outlet boundary conditions and hydrodynamic closure.

Next patch: spatial residual + state layout + `solve_ivp(method='BDF')`,
then benchmark against the current steady 2D solver.
