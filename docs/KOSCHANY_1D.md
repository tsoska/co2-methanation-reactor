# Koschany LHHW for simulate-1d / study-1d

Source: Zimmermann, Bremer, Sundmacher (2020), Chemical Engineering Journal 387, 123704, Appendix A.3, A.25-A.28, Table A.4. https://doi.org/10.1016/j.cej.2019.123704

Run from project root:

    uv run python run_project.py simulate-1d --config configs/koschany_1d.json

Install the three Python files at their existing relative paths plus the new chemistry module and JSON from this package. Preserve your other configs.

The new kinetics section selects koschany_lhhw. Defaults are validated and expanded into the saved result JSON. k_ref=3.46e-4 mol/(gcat s bar) at 555 K, Ea=77500 J/mol; adsorption constants 0.5, 0.44, 0.88 bar^-0.5 and signed adsorption enthalpies 22400,-6200,-10000 J/mol. The adsorption denominator is squared. Keq=137*T^-3.998*exp(158700/(R*T)), pressures in bar. See src/chemistry/koschany.py for configurable keys.

The intrinsic mass rate is multiplied by 1000*rho_cat to obtain mol/(m3 pellet s). rho_cat must denote kg catalyst per m3 pellet. The reactor applies (1-epsilon_bed) exactly once. 1244 kg/m3 is a retained project assumption, not a verified density for the Koschany catalyst.

The same new rate is used at the pellet surface AND throughout integral-Thiele quadrature. The existing approximation retains equal constant species diffusivity (1e-7 m2/s), isothermal pores and spherical first-order interpolation; it is not an exact nonlinear pellet solution or the pellet design of Zimmermann. A 1e-12 bar reactant floor regularizes the empirical singularity at exhaustion; near-depletion states require sensitivity checks.

The JSON retains L=.25 m, D=.025 m, 10 bar, inlet/initial/coolant 573.15 K, 0.04713 mol/s, U=236.6 W/(m2 K), Nz=128. This is a comparison scenario, NOT a validated reproduction of Kiewidt or Zimmermann. It uses a different catalyst kinetic model. The time horizon is 300 s; max_step=1 s is an initial choice requiring temporal convergence near ignition. No full 300 s production run has been validated in this delivery.

Scope: 1D workflow only. Existing legacy configurations retain their previous kinetics. No automatic switch of 2D solvers. Plot temperatures remain Celsius; input and data remain Kelvin.

Validation: independent forward-rate calculation at 555 K, equilibrium cancellation, reverse-rate sign, 4-cell 0.1 s integration, finite fields and mass/energy closure, and legacy config loading. Ignition thresholds still require grid/time convergence and physical validation.
