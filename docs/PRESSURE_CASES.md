# Independent pressure startup cases

Extract into methanation_reactor, alongside run_project.py. Requires the previously installed ignition_scan_update and Koschany model. Existing model/config files are not overwritten.

```powershell
uv run python -m src.workflows.pressure_cases --config configs/koschany_1d_fast.json --output-dir results/pressure_cases_Nz64
```

The input JSON supplies the mesh (use Nz=64 for initial screening), feed molar flow, mole fractions, temperature, geometry, kinetics and solver tolerances. The new configs/pressure_cases.json supplies pressures [5,7.5,10,15,20] bar, coolant 417 K, and settling settings. These are exploratory parameter cases, not literature-validated ignition thresholds.

Each pressure starts independently with the model's original initial_fields(), never the previous pressure's final state. Initial T and mole fractions remain the same; concentrations are computed from the pressure profile and ideal-gas EOS. Currently initial T equals feed T and initial composition equals feed composition. No changes to kinetics or geometry are made.

IMPORTANT: with fixed_molar_flow, feed.pressure_bar defines the nominal pressure used to infer a fixed outlet reservoir pressure from the initial isothermal Ergun estimate. Actual inlet pressure subsequently evolves consistently with EOS/Ergun and specified molar flow. The summary records nominal_pressure_bar, outlet_pressure_bar, and final_inlet_pressure_bar; the x-axis is nominal pressure. This workflow requires boundary.outlet_pressure_bar=null and refuses explicit fixed outlet values to avoid a misleading pressure sweep.

Time is integrated in 25 s chunks, at least 75 s and at most 600 s per pressure. All T and concentration cells must pass the same two-consecutive-window criterion as the coolant scan. BDF tolerances and maximum step come from the base JSON. settling_check_time_s is the time when the numerical settling criterion was met, NOT ignition delay. Peak temperature is the maximum among saved output samples, not a guaranteed continuous-time maximum. Transient boundary deficit includes accumulation and is not identical to instantaneous reaction/feed.

Results, updated after every case:
- pressure_scan.png: final maximum temperature, conversion, settling-check time versus nominal pressure.
- pressure_profiles.png: startup Tmax, boundary deficit, final T(z), and outlet T histories, overlaid for every pressure.
- summary.json / summary.csv: physical outputs, pressure values, settling status, transient sampled temperature peak.
- case_XX/startup_history.npz: stitched physical-time histories from t=0.
- case_XX/cases/.../chunk_XXX/: full concentrations, temperatures, diagnostics and config for every segment.

A case that reaches 600 s without settling is marked as such and subsequent independent cases continue. A solver/configuration failure stops execution rather than hiding it. No automatic ignition classification is imposed. Change pressure values or settling settings in pressure_cases.json and use a new output directory for a changed study.

Ctrl+C interrupts the study. Repeating the same command reuses completed segments. Keep the entire directory tree intact. Resume requires unchanged code/configs; installing new Python modules also changes the conservative source fingerprint used by the earlier coolant scan. Its existing results remain intact, but that older scan may require a new directory if restarted after installing this update.

Validation: actual solver smoke test with two pressures, 4 cells and 0.2 s per case; checked exact independent EOS-consistent initial fields, generated reports and reuse of completed cases. Relaxed settling thresholds were used ONLY for that short functionality test, not in the delivered study JSON. Full user-configuration pressure runs were not executed here.
