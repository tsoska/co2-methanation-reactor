from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from settings.conditions.default_conditions import RUN_WORKFLOW_CONFIG
from src.workflows.workflow_config import (
    NumericsConfig,
    OutputConfig,
    ReactorGeometryConfig,
    Steady1DNumericsConfig,
    TransportConfig,
    TwoDBasicConfig,
    TwoDCoupledLayerConfig,
    TwoDFullyCoupledConfig,
    TwoDFullyCoupledInitializationConfig,
    TwoDFullyCoupledLoggingConfig,
    TwoDFullyCoupledPseudoTransientConfig,
    TwoDFullyCoupledStagnationConfig,
    TwoDMethodOfLinesConfig,
    TwoDNumericsConfig,
    TwoDSolverSelectionConfig,
)

SOLVER_FAMILIES_TO_COMPARE: tuple[str, ...] = (
    "method_of_lines",
    "coupled_layer",
    "fully_coupled",
)

FULLY_COUPLED_METHODS_TO_COMPARE: tuple[str, ...] = (
    "krylov",
    "pseudo_transient",
)

CASE_DESCRIPTIONS: dict[str, str] = {
    "method_of_lines": "Method of lines axial IVP march",
    "coupled_layer": "Layerwise nonlinear marching solver",
    "krylov": "Inexact Newton-Krylov (iterative)",
    "pseudo_transient": "Pseudo-transient damping to steady fully-coupled solution",
}

METHODS_COMPARISON_RUN_OUTPUTS: tuple[str, ...] = (
    "one_d_axial_csv",
    "one_d_summary_plot",
    "one_d_species_plot",
    "two_d_diagnostics_csv",
    "two_d_fully_coupled_residual_csv",
    "two_d_fully_coupled_residual_plot",
    "two_d_validation_axial_centerline_csv",
    "two_d_fields_plot",
    "two_d_condition_plot",
    "two_d_vs_one_d_plot",
)

METHODS_COMPARISON_OUTPUTS: tuple[str, ...] = (
    "comparison_summary_csv",
    "comparison_profiles_plot",
)

GEOMETRY = ReactorGeometryConfig(
    length_m=2.5,
    diameter_m=0.04,
    bed_porosity=0.42,
    particle_diameter_m=2.0e-3,
)

TRANSPORT = TransportConfig(
    axial_species_diffusivity_m2_s=2.0e-5,
    axial_thermal_conductivity_W_m_K=0.55,
)

METHOD_OF_LINES_GENERAL = {
    "axial_solver_method": "BDF",
    "integration_mode": "ivp",
    "axial_solver_rtol": 1.0e-6,
    "axial_solver_atol": 1.0e-9,
    "axial_solver_max_step_m": None,
    "print_progress": True,
    "log_every_n_eval_points": 8,
    "retry_on_stiffness": True,
}

METHOD_OF_LINES = TwoDMethodOfLinesConfig(**METHOD_OF_LINES_GENERAL)

COUPLED_LAYER_GENERAL = {
    "print_progress": True,
    "log_every_n_layers": 8,
    "max_inner_substeps": 8,
    "nonlinearity_temperature_threshold_K_per_m": 5000.0,
    "nonlinearity_rate_ratio_threshold": 10.0,
}

COUPLED_LAYER = TwoDCoupledLayerConfig(**COUPLED_LAYER_GENERAL)

FULLY_COUPLED_GENERAL = {
    "method": "krylov",
    "tolerance": 1.0e-6,
    "accept_residual_inf": 3.0e-2,
    "max_iterations": 80,
}

FULLY_COUPLED_INITIALIZATION = TwoDFullyCoupledInitializationConfig(
    use_mol_initial_guess=True,
    initial_guess_solver="method_of_lines",
    continuation_steps=1,
    source_continuation_steps=1,
)

FULLY_COUPLED_LOGGING = TwoDFullyCoupledLoggingConfig(
    residual_log_every_nfev=25,
    print_residual_log=True,
    write_residual_plot=True,
)

FULLY_COUPLED_STAGNATION = TwoDFullyCoupledStagnationConfig(
    enabled=False,
    min_evaluations=30,
    patience_evaluations=30,
    relative_improvement=1.0e-4,
)

FULLY_COUPLED_PSEUDO_TRANSIENT_TIMESTEP = {
    "dt_initial": 1.0e-2,
    "dt_max": 1.0e6,
    "dt_min": 1.0e-7,
    "dt_growth": 2.0,
    "dt_shrink": 0.25,
}

FULLY_COUPLED_PSEUDO_TRANSIENT_GENERAL = {
    "steps": 80,
    "reject_patience": 4,
    "use_best_state_on_exit": True,
    "inner_method": "df-sane",
    "residual_tolerance": 8.0e-3,
    "backtracking_steps": 8,
    "polish_on_stagnation": True,
    "polish_max_iterations": 40,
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
            algorithm_mode="normal",
            method_of_lines=METHOD_OF_LINES,
            coupled_layer=COUPLED_LAYER,
            fully_coupled=FULLY_COUPLED,
        ),
    ),
    steady_1d=Steady1DNumericsConfig(method="BDF"),
)

OUTPUT = OutputConfig(
    results_root=Path("results") / "normal_methods_comparison",
    write_plots=True,
    run_2d=True,
    run_1d=True,
    requested_outputs=METHODS_COMPARISON_RUN_OUTPUTS,
)

RUN_WORKFLOW_CONFIG_METHODS_COMPARISON = replace(
    RUN_WORKFLOW_CONFIG,
    geometry=GEOMETRY,
    transport=TRANSPORT,
    numerics=NUMERICS,
    output=OUTPUT,
)

__all__ = [
    "RUN_WORKFLOW_CONFIG_METHODS_COMPARISON",
    "SOLVER_FAMILIES_TO_COMPARE",
    "FULLY_COUPLED_METHODS_TO_COMPARE",
    "CASE_DESCRIPTIONS",
    "METHODS_COMPARISON_RUN_OUTPUTS",
    "METHODS_COMPARISON_OUTPUTS",
]
