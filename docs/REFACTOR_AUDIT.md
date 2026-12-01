# Consolidation audit — 2026-10-31

## What changed

- Added `run_project.py` exposing `simulate`, `study`, `analyze`, and `verify`.
- Extracted the original 2D transient reactor factory into `src/workflows/reactor_factory.py`; equations, solver classes, and physics are unchanged.
- Added `src/workflows/transient_simulation.py` for one independent production run with validated JSON configuration, complete time-series NPZ, CSV history and plots. Saved volume averages use **actual nonuniform annular cell faces**.
- Added `src/workflows/convergence_study.py`, preserving existing convergence result schema so old NPZ+JSON remain readable.
- Moved offline postprocessing tools into `verification/` with intent-based names, and diagnostic helper modules to descriptive names under the existing solver package.
- Moved historical runnable examples to `archive/legacy_scripts/`, preserving them and their regression test imports.
- Flattened an accidentally nested `settings/settings/` and `validation_sources/validation_sources/` from the uploaded archive.
- Repaired the *existing test-only setup* in `tests/test_transient_scaffold.py`: instantiate the intended 4×3 model rather than changing `model.inputs.grid` after constructor-bound operators had been initialized. This does **not** modify any solver or physical equation.
- Added `pyproject.toml`, `configs/`, `.gitignore`, new verification tests, README and meeting brief.

## Verified

- `simulate` small reacting BDF run completed; writes JSON, NPZ, CSV and both figures.
- `study` with 2×2/3×2 and 2×2/2×3 real BDF runs completed.
- `analyze` profile, axial, radial and wall-heat-flux offline pipelines ran on new outputs.
- The production factory and original archived builder produced numerical histories matching to absolute tolerance `1e−11` for gas, solid and all species in an identical small 2×2 reacting case.
- Independent test batches: **82 tests (+6 subtests)**, **32 tests (+4 subtests)**, **34 tests (2 skipped)** and **4 new public-interface tests** passed. These batches overlap; totals should not be added to infer unique test count.
- `python -m compileall -q .` passed for Python sources in the checked environment.

## Not verified

- The entire 167+ collected-test suite in one uninterrupted invocation was **not completed**: a group containing costlier tests exceeded the execution-time limit. No claim is made that all tests pass on every system.
- The expensive 8×12/6-shell/5-s reference simulation was **not re-run** after refactoring. Its parameter configuration is copied, but that long-run regression should be performed on the user's machine when practical.
- No external experimental validation or full spatial/time-asymptotic convergence proof is implied.
- The secondary code-defined `src/workflows/launcher.py` workflows remain for compatibility, rather than being fully merged into JSON-based production configuration.
- Config JSON does not yet expose all kinetic, feed and reactor geometry constants; those still live in existing physics defaults/factory. No global architecture rewrite of all scientific modules was attempted.
- `simulate` NPZ saves **full transient fields**; `study` NPZ saves final fields and scalar traces in the older convergence schema. Offline `analyze` presently expects the `study` schema.

## Reproducibility / historical provenance

Original upload: `methanation_reactor_without_pycache_and_results.zip`. It contains development materials but no `results/`. The distributed consolidated ZIP keeps all historical scripts/notes in `archive/` and leaves newly generated results out. Keep your original archive and your previously generated simulation results as separate backups.
