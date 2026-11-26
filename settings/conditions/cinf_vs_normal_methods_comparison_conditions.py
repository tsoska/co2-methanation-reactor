"""
Settings for the CINF vs normal methods comparison workflow.

This file controls which solver families and fully coupled submethods are compared, the shared
physics / grid settings, and which output artefacts are written.

CINF vs normal comparison
-------------------------
The workflow automatically runs every configured solver case twice: once with
``code_path="normal"`` and once with ``code_path="cinf"``.  The physics, grid, and tolerances
are *identical* between the two runs so that all output differences are purely
attributable to the code path implementation, not a changed reactor setup.

Solver naming
-------------
``CINF_VS_NORMAL_METHODS_COMPARISON_SOLVER_FAMILIES`` contains the solver families:
``method_of_lines``, ``coupled_layer``, and ``fully_coupled``.  Krylov, hybr,
df-sane, and broyden1 are not solver families; they are fully coupled nonlinear
submethods and live in ``CINF_VS_NORMAL_METHODS_COMPARISON_SUBMETHODS``.

Outputs
-------
CINF_VS_NORMAL_METHODS_COMPARISON_OUTPUTS selects which plots / CSVs are written.  The full
set of keys is:
    "two_d_fields_plot"             individual 2-D field plots per method/path
    "cinf_vs_normal_fields_plot"    side-by-side 2-D field comparison per solver case
    "cinf_vs_normal_axial_plot"     axial profile overlay per solver case
    "all_cases_multi_profile_plot"  master figure: rows=profiles, cols=solver cases
    "all_methods_residual_plot"     per-method residual convergence
    "comparison_summary_csv"        scalar outlet summary table
    "one_d_axial_csv"               1-D reference axial CSV
    "one_d_summary_plot"            1-D reference summary figure
    "one_d_species_plot"            1-D reference species profiles
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from settings.conditions.default_conditions import RUN_WORKFLOW_CONFIG
from src.workflows.workflow_config import (
    NumericsConfig,
    OutputConfig,
    Steady1DNumericsConfig,
    TransportConfig,
    TwoDBasicConfig,
    TwoDCinfConfig,
    TwoDFullyCoupledConfig,
    TwoDFullyCoupledInitializationConfig,
    TwoDFullyCoupledLoggingConfig,
    TwoDFullyCoupledPseudoTransientConfig,
    TwoDFullyCoupledStagnationConfig,
    TwoDNumericsConfig,
    TwoDSolverSelectionConfig,
)

# ---------------------------------------------------------------------------
# Solver families to sweep.  Each is run as normal first, then CINF.
# ---------------------------------------------------------------------------
CINF_VS_NORMAL_METHODS_COMPARISON_SOLVER_FAMILIES: tuple[str, ...] = (
    "method_of_lines",
    "coupled_layer",
    "fully_coupled",
)

# Nonlinear fully coupled submethods.  These are used only when the solver family
# is "fully_coupled".
CINF_VS_NORMAL_METHODS_COMPARISON_SUBMETHODS: tuple[str, ...] = (
    "hybr",
    "krylov",
    "df-sane",
    "broyden1",
)

# ---------------------------------------------------------------------------
# Output artefacts
# ---------------------------------------------------------------------------
CINF_VS_NORMAL_METHODS_COMPARISON_OUTPUTS: tuple[str, ...] = (
    "two_d_fields_plot",
    "cinf_vs_normal_fields_plot",
    "cinf_vs_normal_axial_plot",
    "all_cases_multi_profile_plot",
    "all_methods_residual_plot",
    "comparison_summary_csv",
    "one_d_axial_csv",
    "one_d_summary_plot",
    "one_d_species_plot",
)

# ---------------------------------------------------------------------------
# Numerics shared between normal and CINF runs
# ---------------------------------------------------------------------------
TRANSPORT = TransportConfig(
    axial_species_diffusivity_m2_s=2.0e-5,
    axial_thermal_conductivity_W_m_K=0.55,
)

FULLY_COUPLED_GENERAL = {
    "method": "krylov",
    "tolerance": 1.0e-6,
    "accept_residual_inf": 1.0e-3,
    "max_iterations": 60,
}

FULLY_COUPLED_INITIALIZATION = TwoDFullyCoupledInitializationConfig(
    use_mol_initial_guess=True,
)

FULLY_COUPLED_LOGGING = TwoDFullyCoupledLoggingConfig(
    residual_log_every_nfev=10,
    print_residual_log=True,
    write_residual_plot=False,
)

FULLY_COUPLED_STAGNATION = TwoDFullyCoupledStagnationConfig(
    enabled=True,
    min_evaluations=30,
    patience_evaluations=30,
    relative_improvement=1.0e-4,
)

FULLY_COUPLED_PSEUDO_TRANSIENT_TIMESTEP = {
    "dt_min": 1.0e-7,
}

FULLY_COUPLED_PSEUDO_TRANSIENT_GENERAL = {
    "reject_patience": 4,
    "use_best_state_on_exit": True,
}

FULLY_COUPLED_PSEUDO_TRANSIENT = TwoDFullyCoupledPseudoTransientConfig(
    **FULLY_COUPLED_PSEUDO_TRANSIENT_TIMESTEP,
    **FULLY_COUPLED_PSEUDO_TRANSIENT_GENERAL,
)

FULLY_COUPLED = TwoDFullyCoupledConfig(
    **FULLY_COUPLED_GENERAL,
    initialization=FULLY_COUPLED_INITIALIZATION,
    logging=FULLY_COUPLED_LOGGING,
    stagnation=FULLY_COUPLED_STAGNATION,
    pseudo_transient=FULLY_COUPLED_PSEUDO_TRANSIENT,
)

NUMERICS = NumericsConfig(
    two_d=TwoDNumericsConfig(
        basic=TwoDBasicConfig(Nz=48, Nr=18, radial_discretization="fvm"),
        solver=TwoDSolverSelectionConfig(
            solver_type="fully_coupled",
            algorithm_mode="cinf",
            fully_coupled=FULLY_COUPLED,
        ),
        cinf=TwoDCinfConfig(),
    ),
    steady_1d=Steady1DNumericsConfig(method="BDF", print_progress=True, log_every_n_eval_points=25),
)

OUTPUT = OutputConfig(
    results_root=Path("results"),
    write_plots=True,
    run_2d=True,
    run_1d=True,
    requested_outputs=CINF_VS_NORMAL_METHODS_COMPARISON_OUTPUTS,
)

RUN_WORKFLOW_CONFIG_CINF_VS_NORMAL_METHODS_COMPARISON = replace(
    RUN_WORKFLOW_CONFIG,
    transport=TRANSPORT,
    numerics=NUMERICS,
    output=OUTPUT,
)

__all__ = [
    "CINF_VS_NORMAL_METHODS_COMPARISON_SOLVER_FAMILIES",
    "CINF_VS_NORMAL_METHODS_COMPARISON_SUBMETHODS",
    "CINF_VS_NORMAL_METHODS_COMPARISON_OUTPUTS",
    "RUN_WORKFLOW_CONFIG_CINF_VS_NORMAL_METHODS_COMPARISON",
]
