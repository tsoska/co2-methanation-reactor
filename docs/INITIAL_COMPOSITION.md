# Initial bed composition study

Extract into methanation_reactor. Replace src/workflows/pseudohomogeneous_1d.py and the supplied _pellet_integral.py with the new versions. Existing user JSONs are not replaced. Requires the previous Koschany and ignition scan updates; flow_cases.py is included unchanged as a shared reporting dependency.

```powershell
uv run python -m src.workflows.initial_composition_cases --config configs/koschany_1d_fast.json --output-dir results/initial_composition_Nz64
```

Four independent initial fills are defined in configs/initial_composition_cases.json:
1. feed: initial mole fractions equal the actual feed JSON.
2. Pure N2: initial nitrogen fraction 1.
3. Pure CO2: initial carbon dioxide fraction 1.
4. half_feed_half_N2: half the actual feed mixture plus half nitrogen.
For CO2=0.2,H2=0.8 feed, case 4 is CO2=0.1,H2=0.4,N2=0.5. Cases are exploratory numerical comparisons, not laboratory operating instructions.

Only initial fractions differ between cases. Constant feed composition is inherited from --config. Nominal pressure=10 bar, total molar feed=0.04713 mol/s and coolant=417 K are explicit study overrides. Initial temperature equals feed temperature under the existing one-temperature model; with the earlier baseline this is 573.15 K. Geometry, Nz, kinetic parameters, tolerances and max_step_s come from --config. The directory name does not set Nz.

The new optional top-level physical-config key initial_mole_fractions accepts a mapping of CO2,H2,CH4,H2O,N2. Missing species are zero. Fractions must be nonnegative, finite and sum to one (within 1e-10). With no key, the former initial_fields implementation is unchanged. A loaded restart takes precedence over the initial fractions, allowing segment continuation of each individual case.

All cases preserve the same initial temperature and pressure profile from the existing feed-based Ergun initialization. C_i=x_i P/(RT), so total concentrations are identical while component concentrations differ. This is a specified initial condition, not an assertion that the original feed-based velocity/pressure profile is a steady solution for every initial gas. The model adjusts hydraulics during startup. Feed composition and inlet species fluxes are unchanged.

The principal comparison is transient history. Different initial fills may reach the same final state; that is a valid result. Settling-check time is NOT ignition delay. The global reaction rate divided by inlet CO2 flow is plotted for transient comparison: it is not strictly a conversion during startup and can exceed one when initial bed CO2 is consumed. The boundary deficit can also be misleading during initial displacement; both diagnostics remain stored separately. No automatic ignition labels are assigned.

Outputs in results/initial_composition_Nz64:
- composition_profiles.png: Tmax(t), reaction/feed, final T(z), outlet T(t).
- composition_summary.png: final Tmax, final boundary deficit and settling-check time per initial fill; orange indicates an unsettled case.
- summary.json / summary.csv: metrics, explicit initial and feed fractions, settling status.
- case_XX/startup_history.npz: complete stitched diagnostic history.
- case_XX/cases/.../chunk_XXX/: complete state arrays and case configuration.

As before: 25 s segments, minimum 75 s, maximum 600 s, two consecutive settling windows. Unsettled cases are recorded and independent cases continue. Solver errors stop execution. Ctrl+C and repeating the identical command reuses completed segments. Changed settings/code require a new output directory. Installing this change invalidates earlier study code fingerprints for resuming; existing results remain intact. Finish any currently running earlier study before installing the update.

Validation: unchanged baseline initialization; four initial fills preserve total C, T and feed composition; invalid fractions rejected; short real-solver runs of all four fills, exact initial array checks and completed-run reuse. Smoke runs use 4 cells and relaxed settling thresholds solely for functionality. Delivered settings retain normal thresholds. Full 64-cell physical startup simulations were not run here.

Pellet boundary correction: when the admissible concentration-path integral is zero and intrinsic rate is nonzero, effective rate is now zero (eta=0), rather than erroneously eta=1. This prevents the regularized kinetic formula from consuming unavailable species in pure initial fills. Kinetic parameters are unchanged. States with positive path integrals use the original formula.
