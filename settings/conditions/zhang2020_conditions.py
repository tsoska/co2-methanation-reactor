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
    TaylorStudyConfig,
    TwoDBasicConfig,
    TwoDCinfConfig,
    TwoDFullyCoupledConfig,
    TwoDFullyCoupledInitializationConfig,
    TwoDMethodOfLinesConfig,
    TwoDNumericsConfig,
    TwoDSolverSelectionConfig,
    TransportConfig,
)

INLET = InletConditions(
    pressure_bar=6.01325,
    temperature_K=473.15,
    total_molar_flow_mol_per_s=0.0372,
    mole_fractions={
        "CO2": 0.191,
        "H2": 0.759,
        "CH4": 0.0,
        "H2O": 0.0,
        "N2": 0.050,
    },
)

GEOMETRY = ReactorGeometryConfig(
    length_m=1.5,
    diameter_m=0.028,
    bed_porosity=0.481,
    particle_diameter_m=3.0e-3,
)

COOLING = CoolingConfig(
    wall_temperature_K=473.15,
    wall_heat_transfer_W_per_m2_K=700.0,
)

# Kinetics model options:
# - "project_default"
# - "zhang_a"
# - "zhang_b"
# - "zhang_c"
# Notes from Zhang comparisons:
# - Model A often uses author scaling 1/8.
# - Model C often uses author scaling 1/40.
# - Models B/C were compared at kinetic temperature 623 K in the paper.
KINETICS = KineticsConfig(
    catalyst_density_kg_per_m3=2081.0,
    pre_exponential_mol_per_m3_s_atm_order=1.8e4,
    activation_energy_J_per_mol=70_000.0,
    reaction_order=0.15,
    reversible=True,
    model_name="zhang_a",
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
    "two_d_axial_cinf_csv",
    "two_d_validation_axial_centerline_csv",
    "two_d_validation_radial_peak_csv",
    "two_d_validation_radial_outlet_csv",
    "two_d_fields_plot",
)

OUTPUTS_COMPARISON: tuple[str, ...] = (
    "two_d_vs_one_d_plot",
)

OUTPUTS_DIAGNOSTICS: tuple[str, ...] = (
    "two_d_diagnostics_csv",
    "two_d_condition_plot",
)

ZHANG2020_WORKFLOW_OUTPUTS: tuple[str, ...] = (
    OUTPUTS_1D
    + OUTPUTS_2D
    + OUTPUTS_COMPARISON
    + OUTPUTS_DIAGNOSTICS
)

METHOD_OF_LINES_GENERAL = {
    "axial_solver_method": "BDF",
    "axial_solver_rtol": 1.0e-6,
    "axial_solver_atol": 1.0e-9,
    "axial_solver_max_step_m": None,
    "print_progress": True,
    "log_every_n_eval_points": 8,
}

METHOD_OF_LINES = TwoDMethodOfLinesConfig(**METHOD_OF_LINES_GENERAL)

NUMERICS = NumericsConfig(
    two_d=TwoDNumericsConfig(
        basic=TwoDBasicConfig(Nz=64, Nr=20, radial_discretization="fvm"),
        solver=TwoDSolverSelectionConfig(
            solver_type="method_of_lines",
            algorithm_mode="cinf",
            method_of_lines=METHOD_OF_LINES,
        ),
        cinf=TwoDCinfConfig(fixed_rk_substeps_per_layer=64),
    ),
    steady_1d=Steady1DNumericsConfig(method="BDF", print_progress=True, log_every_n_eval_points=25),
)

OUTPUT = OutputConfig(
    results_root=Path("results") / "zhang2020",
    write_plots=True,
    run_2d=True,
    run_1d=True,
    requested_outputs=ZHANG2020_WORKFLOW_OUTPUTS,
)

TAYLOR = TaylorStudyConfig(
    enabled=False,
    differentiation=TaylorDifferentiationConfig(method="jax"),
)

SOURCE_VALIDATION = SourceValidationConfig(
    enabled=True,
    source_name="zhang2020",
    write_validation_plots=True,
)

RUN_WORKFLOW_CONFIG_ZHANG2020 = ReactorWorkflowConfig(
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
