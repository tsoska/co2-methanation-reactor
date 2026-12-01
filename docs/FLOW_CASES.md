# Independent molar-flow startup cases

Extract into methanation_reactor next to run_project.py. Requires the installed ignition_scan_update and Koschany model. Existing physical JSONs and source files are not replaced.

```powershell
uv run python -m src.workflows.flow_cases --config configs/koschany_1d_fast.json --output-dir results/flow_cases_Nz64
```

The new configs/flow_cases.json defines:
- baseline_mol_s: 0.04713 total molar feed, not CO2-only flow.
- flow_factors: [0.5, 0.75, 1, 1.25, 1.5].
- Resulting flows: 0.023565, 0.0353475, 0.04713, 0.0589125, 0.070695 mol/s.
- pressure_bar: nominal 10 bar; coolant_K: 417 K.

These explicitly override total flow, nominal pressure and coolant from --config. Geometry, feed composition and temperature, kinetics, mesh and BDF tolerances remain those of --config. Use the existing fast JSON for 64 cells. The directory name does not itself set Nz.

Each case starts independently from initial_fields(), with the same initial temperature and mole fractions. Initial concentration fields obey ideal gas EOS and the corresponding initial Ergun pressure profile. Every segment within one case restarts from its own preceding segment; no state is transferred across flow cases.

With fixed_molar_flow, nominal feed.pressure_bar is the reference for inferring outlet pressure with the initial isothermal Ergun estimate. Actual inlet pressure is solved dynamically; it is not clamped exactly to 10 bar. The study records nominal_pressure_bar, outlet_pressure_bar and final_inlet_pressure_bar. boundary.outlet_pressure_bar must be null. Hence this is a flow study at fixed nominal pressure, with the model's consistent hydraulic response.

Integration: 25 s segments, at least 75 s and at most 600 s per case. Two consecutive windows must pass the all-cell temperature/concentration settling criteria. An unsettled case is marked and the next independent case still runs. Solver/configuration errors stop the study. Settling-check time is not ignition delay. Transient boundary deficit includes storage. The sampled peak temperature may miss a peak between stored times. No automatic ignition/non-ignition labels are imposed.

Results are refreshed after each case in results/flow_cases_Nz64:
- flow_scan.png: final Tmax, conversion and settling-check time versus total molar flow.
- flow_profiles.png: Tmax(t), transient boundary deficit, final T(z), outlet T(t).
- summary.json and summary.csv: numerical values and settling diagnostics.
- case_XX/startup_history.npz: stitched histories with physical time from zero.
- case_XX/cases/.../chunk_XXX/: complete state and configuration per segment.

Ctrl+C and repeating the identical command reuses completed segments. Changed settings/code require a new --output-dir. Keep the full result tree. Installing a new module changes the conservative source fingerprint used by earlier studies; their saved outputs remain intact, but resuming old pressure/coolant studies may require a new directory.

Validation: all five flows passed model construction. Two short real-solver tests at 0.5 and 1.5 times baseline checked actual prescribed feed, independent EOS-consistent initial states, generated outputs and resume. These used 4 cells and loose settling criteria solely as a functionality test. Delivered criteria are unchanged from the earlier studies. Full 64-cell physical cases were not run here.
