# Patch 10C — Performance optimization (no changes to physical equations)

Install on top of **Patch 10B**. Precompute temperature/pressure-dependent kinetic terms once per local nonlinear pellet solve; continue to evaluate composition-dependent rate at every nonlinear iteration. This avoids repeated NASA thermodynamics/equilibrium evaluation in the default power-law kinetic model. Other kinetic models automatically fall back to the original evaluator.

Configuration switch (for reproducibility): `pellet_fvm_fast_kinetics=True` by default. Use `pellet_fvm_fast_kinetics=False` to run the unoptimized rate evaluation. The legacy configured effectiveness scaling is preserved exactly; with non-unit kinetic effectiveness factors this scaling should be independently audited.

PowerShell:

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage10C_patch.zip -DestinationPath . -Force
uv run python -m unittest tests.test_transient_pellet_fvm tests.test_transient_pellet_fvm_coupled tests.test_transient_pellet_fvm_fast -v
uv run python run_transient_stage10c.py
uv run python run_transient_stage10c.py --film
```

Optional, significantly more expensive **full BDF** comparison:

```powershell
uv run python run_transient_stage10c.py --full
uv run python run_transient_stage10c.py --film --full
```

Or run the original Stage 10B smoke experiments after optimization:

```powershell
uv run python run_transient_stage10b.py
uv run python run_transient_stage10b.py --film
```

**Verification:** 17 targeted tests (10A/10B/10C) passed on a clean overlay installation. The fully coupled Stage 10B BDF smoke cases also completed with the optimization enabled: 14.30 s without film and 6.68 s with film on the single-thread reference environment, with expected rates, temperature fields and very small species/energy balance residuals. Old/new local reaction rates agree to about 3.6e-15 mol/(m³cat·s). Measured local speedup ~2.9x without film and ~3.7x with film on the supplied 2×2 case. Initial full-reactor RHS agrees old vs new. The complete historical test suite did not finish under the execution limit. The full BDF **old-versus-new speedup** was not established because the slow-control run exceeded the execution limit. Do not extrapolate local timing to a large BDF run.

The Stage 10B model assumptions remain unchanged: quasi-steady isothermal intrapellet profiles, equal species diffusivity, simplified Stefan transport, quasi-steady EOS/Ergun closure, donor_enthalpy interface-energy model not experimentally validated, and 2×2/4-shell grid not converged.

For timing reproducibility on Windows, you may optionally set `$env:OPENBLAS_NUM_THREADS="1"`, `$env:OMP_NUM_THREADS="1"`, `$env:MKL_NUM_THREADS="1"` **before** running `uv run python ...`. Threading effects depend on your BLAS installation and hardware.
