# Stage 9 (compatible with 8.2) — spherical pellet Thiele surrogate

**Dependency:** Patches 1–8, 8.1 and 8.2. Do **not** also install the old `methanation_stage9_patch.zip`, which would overwrite the 8.1/8.2 energy corrections.

This update introduces an *optional* local `pellet_model="spherical_first_order"` with `pellet_effective_diffusivity_m2_s=1e-7` (trial value). It composes with `mass_transfer_model="film"`, and keeps all 3 Patch 8.2 `reaction_energy_split` options. Existing default energy selection remains `internal` for backwards compatibility; the new demo explicitly chooses `donor_enthalpy`.

The first-order Thiele sphere is an **approximation** applied to nonlinear multicomponent methanation kinetics. It is **NOT** an internal numerical pellet-FVM model. Its `eta` is interpreted as a sensitivity estimate, not validated catalyst effectiveness. It does not resolve pore concentration or temperature fields or film chemistry beyond the existing algebraic approximation. In particular, do not count it as proof of realistic pellet physics.

Run from the project root:

```powershell
Expand-Archive -Path ..\methanation_stage9_compatible_8_2.zip -DestinationPath . -Force
uv run python -m unittest discover -s tests -p "test_transient*.py" -v
uv run python run_transient_stage9.py
```

The four-case demo runs for 0.01 s by default for a reasonable smoke test; `uv run python run_transient_stage9.py --full` extends it to 0.05 s, which may be **slow** with the film/pellet inner nonlinear root. `results/transient_stage9_pellet_comparison.npz` and JSON are overwritten by subsequent runs.

Physical-model caveats remain: donor enthalpy is not independently validated, Ergun is quasi-steady, pore diffusivity and film km are illustrative, and spatial grid convergence remains outstanding.
