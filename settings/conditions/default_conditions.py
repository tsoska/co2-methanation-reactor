from __future__ import annotations

from pathlib import Path

from src.main import (
    CoolingConfig,
    InletConditions,
    KineticsConfig,
    NumericsConfig,
    OutputConfig,
    ReactorGeometryConfig,
    ReactorWorkflowConfig,
    SourceValidationConfig,
    Steady1DNumericsConfig,
    TaylorDifferentiationConfig,
    TaylorExpansionConfig,
    TaylorStudyConfig,
    TwoDBasicConfig,
    TwoDCoupledLayerConfig,
    TwoDCinfConfig,
    TwoDFullyCoupledConfig,
    TwoDFullyCoupledInitializationConfig,
    TwoDFullyCoupledLoggingConfig,
    TwoDFullyCoupledPseudoTransientConfig,
    TwoDMethodOfLinesConfig,
    TwoDNumericsConfig,
    TwoDSolverSelectionConfig,
    TransportConfig,
)

INLET = InletConditions(
    pressure_bar=20.0,
    temperature_K=550.0,
    total_molar_flow_mol_per_s=0.5,
    mole_fractions={
        "CO2": 0.20,
        "H2": 0.78,
        "CH4": 0.0,
        "H2O": 0.0,
        "N2": 0.02,
    },
)

GEOMETRY = ReactorGeometryConfig(
    length_m=2.0,
    diameter_m=0.040,
    bed_porosity=0.42,
    particle_diameter_m=2.0e-3,
)

COOLING = CoolingConfig(
    wall_temperature_K=500.0,
    wall_heat_transfer_W_per_m2_K=200.0,
)

KINETICS = KineticsConfig(
    catalyst_density_kg_per_m3=1244.0,
    pre_exponential_mol_per_m3_s_atm_order=1.8e4,
    activation_energy_J_per_mol=70_000.0,
    reaction_order=0.15,
    reversible=True,
    model_name="project_default",
    zhang_apply_author_scaling=True,
    zhang_temperature_override_K=None,
)

TRANSPORT = TransportConfig(
    axial_species_diffusivity_m2_s=2.0e-5,
    axial_thermal_conductivity_W_m_K=0.55,
)

OUTPUTS_1D: tuple[str, ...] = (
    "one_d_axial_csv",
    "one_d_summary_plot",
    "one_d_species_plot",
)

OUTPUTS_2D: tuple[str, ...] = (
    "two_d_axial_normal_csv",
    "two_d_fields_plot",
)

OUTPUTS_COMPARISON: tuple[str, ...] = (
    "two_d_vs_one_d_plot",
)

OUTPUTS_DIAGNOSTICS: tuple[str, ...] = (
    "two_d_diagnostics_csv",
    "two_d_condition_plot",
    "two_d_fully_coupled_residual_csv",
    "two_d_fully_coupled_residual_plot",
)

DEFAULT_WORKFLOW_OUTPUTS: tuple[str, ...] = (
    OUTPUTS_1D
    + OUTPUTS_2D
    + OUTPUTS_COMPARISON
)

FULLY_COUPLED_GENERAL = {
    "method": "krylov",
    "tolerance": 1.0e-6,
    "accept_residual_inf": 9.0e-3,
    "max_iterations": 100,
}

FULLY_COUPLED_INITIALIZATION = TwoDFullyCoupledInitializationConfig(
    use_mol_initial_guess=False,
    initial_guess_solver="coupled_layer",
    continuation_steps=1,
    source_continuation_steps=1,
)

FULLY_COUPLED_LOGGING = TwoDFullyCoupledLoggingConfig(
    residual_log_every_nfev=20,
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
    pseudo_transient=FULLY_COUPLED_PSEUDO_TRANSIENT,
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

NUMERICS = NumericsConfig(
    two_d=TwoDNumericsConfig(
        basic=TwoDBasicConfig(
            Nz=200,
            Nr=50,
            radial_discretization="fvm",
        ),
        solver=TwoDSolverSelectionConfig(
            solver_type="method_of_lines",
            algorithm_mode="normal",
            method_of_lines=METHOD_OF_LINES,
        ),
    ),
    steady_1d=Steady1DNumericsConfig(
        method="BDF",
        print_progress=True,
        log_every_n_eval_points=25,
    ),
)

OUTPUT = OutputConfig(
    results_root=Path("results"),
    write_plots=True,
    run_2d=True,
    run_1d=True,
    requested_outputs=DEFAULT_WORKFLOW_OUTPUTS,
)

TAYLOR = TaylorStudyConfig(
    enabled=False,
    differentiation=TaylorDifferentiationConfig(
        method="jax",
    ),
    expansion=TaylorExpansionConfig(
        max_order=3,
        evaluation_points=(
            (2.2, 0.030, 20.5, 552.0, 502.0, 210.0),
            (1.8, 0.025, 19.5, 548.0, 498.0, 190.0),
            (2.5, 0.028, 21.0, 555.0, 505.0, 220.0),
        ),
        variable_names=(
            "L_m",
            "D_m",
            "P_in_bar",
            "T_in_K",
            "T_wall_K",
            "h_wall_W_m2_K",
        ),
    ),
)

SOURCE_VALIDATION = SourceValidationConfig(
    enabled=False,
    source_name=None,
)

RUN_WORKFLOW_CONFIG = ReactorWorkflowConfig(
    inlet=INLET,
    geometry=GEOMETRY,
    cooling=COOLING,
    kinetics=KINETICS,
    transport=TRANSPORT,
    numerics=NUMERICS,
    output=OUTPUT,
    source_validation=SOURCE_VALIDATION,
    taylor_study=TAYLOR,
)
