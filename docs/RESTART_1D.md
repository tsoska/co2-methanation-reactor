# Restart comparison
Extract into the project folder containing run_project.py. Existing configs are not included or overwritten.
Run from PowerShell:

    .\compare_417.ps1

Or pass your actual config:

    .\compare_417.ps1 -Config configs/my_config.json

Four simulations inherit all settings, including duration, from that config. Only coolant and output directory are overridden. Seeds at 410 and 423 K both start from the usual uniform initial state. Their final complete concentration and temperature fields seed two runs at 417 K. Each restarted run uses a new local time starting at zero; t_end_s is additional duration. Inspect the two seed trajectories for settling before interpreting the comparison.

Compare results/restart_test/417_from_410/reactor_1d.png and 417_from_423/reactor_1d.png (also JSON, NPZ and Excel). Different final profiles alone do not prove steady-state multiplicity: extend both runs until drift is negligible and verify grid/time convergence. Same profiles mean no multiplicity detected for these two starting states, not proof of uniqueness. No automatic ignition classification is imposed.

For extension, use --restart FILE.npz with a different --output-dir. All species and temperature are restored exactly, without mesh interpolation. Current configuration controls the new operating conditions. Use unchanged geometry, feed, kinetics and discretization for this coolant study. Legacy 1D NPZ files require their companion JSON; newer NPZ contain species order. Different mesh, invalid fields and overwriting the input NPZ are rejected.

Validation: 4-cell 0.2 s uninterrupted run agrees with two 0.1 s runs within declared tolerances; exact initial field transfer, mesh mismatch and input overwrite guards tested. Full 128-cell hysteresis runs remain to be executed with the user's current configuration.
