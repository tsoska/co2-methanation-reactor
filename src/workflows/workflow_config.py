from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


# ---------------------------------------------------------------------------
# Inlet feed (pressure, temperature, flow, composition)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InletConditions:
    pressure_bar: float = 20.0
    temperature_K: float = 550.0
    total_molar_flow_mol_per_s: float = 2.0
    mole_fractions: Mapping[str, float] = field(
        default_factory=lambda: {
            "CO2": 0.20,
            "H2": 0.78,
            "CH4": 0.0,
            "H2O": 0.0,
            "N2": 0.02,
        }
    )

    @property
    def pressure_Pa(self) -> float:
        return self.pressure_bar * 1.0e5


# ---------------------------------------------------------------------------
# Reactor geometry / packed bed
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReactorGeometryConfig:
    length_m: float = 2.0
    diameter_m: float = 0.025
    bed_porosity: float = 0.42
    particle_diameter_m: float = 2.0e-3


# ---------------------------------------------------------------------------
# Cooling jacket / wall heat transfer
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CoolingConfig:
    wall_temperature_K: float = 500.0
    wall_heat_transfer_W_per_m2_K: float = 350.0


# ---------------------------------------------------------------------------
# Effective transport / physical closure parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TransportConfig:
    axial_species_diffusivity_m2_s: float = 2.0e-5
    axial_thermal_conductivity_W_m_K: float = 0.55


# ---------------------------------------------------------------------------
# Catalyst + kinetics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KineticsConfig:
    catalyst_density_kg_per_m3: float = 1244.0
    pre_exponential_mol_per_m3_s_atm_order: float = 1.8e4
    activation_energy_J_per_mol: float = 70_000.0
    reaction_order: float = 0.15
    reversible: bool = True
    model_name: str = "project_default"
    zhang_apply_author_scaling: bool = True
    zhang_temperature_override_K: float | None = None


# ---------------------------------------------------------------------------
# Discretization / numerical solver settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TwoDBasicConfig:
    Nz: int = 128
    Nr: int = 48
    radial_discretization: str = "fvm"


@dataclass(frozen=True)
class TwoDSolverSelectionConfig:
    solver_type: str = "coupled_layer"
    algorithm_mode: str = "normal"
    method_of_lines: TwoDMethodOfLinesConfig | None = None
    coupled_layer: TwoDCoupledLayerConfig | None = None
    fully_coupled: TwoDFullyCoupledConfig | None = None

    @property
    def resolved_method_of_lines(self) -> TwoDMethodOfLinesConfig:
        return self.method_of_lines or TwoDMethodOfLinesConfig()

    @property
    def resolved_coupled_layer(self) -> TwoDCoupledLayerConfig:
        return self.coupled_layer or TwoDCoupledLayerConfig()

    @property
    def resolved_fully_coupled(self) -> TwoDFullyCoupledConfig:
        return self.fully_coupled or TwoDFullyCoupledConfig()


@dataclass(frozen=True)
class TwoDMethodOfLinesConfig:
    axial_solver_method: str = "BDF"
    integration_mode: str = "ivp"
    axial_solver_rtol: float = 1.0e-6
    axial_solver_atol: float = 1.0e-9
    axial_solver_max_step_m: float | None = None
    print_progress: bool = True
    log_every_n_eval_points: int = 8
    retry_on_stiffness: bool = True


@dataclass(frozen=True)
class TwoDCoupledLayerConfig:
    print_progress: bool = True
    log_every_n_layers: int = 8
    max_inner_substeps: int = 8
    nonlinearity_temperature_threshold_K_per_m: float = 5000.0
    nonlinearity_rate_ratio_threshold: float = 10.0


@dataclass(frozen=True)
class TwoDFullyCoupledInitializationConfig:
    use_mol_initial_guess: bool = True
    initial_guess_solver: str = "method_of_lines"
    continuation_steps: int = 4
    source_continuation_steps: int = 1


@dataclass(frozen=True)
class TwoDFullyCoupledLoggingConfig:
    residual_log_every_nfev: int = 5
    print_residual_log: bool = True
    write_residual_plot: bool = True


@dataclass(frozen=True)
class TwoDFullyCoupledStagnationConfig:
    enabled: bool = True
    min_evaluations: int = 30
    patience_evaluations: int = 40
    relative_improvement: float = 1.0e-4


@dataclass(frozen=True)
class TwoDFullyCoupledPseudoTransientConfig:
    dt_initial: float = 1.0e-3
    dt_max: float = 1.0e6
    dt_min: float = 1.0e-8
    dt_growth: float = 1.5
    dt_shrink: float = 0.25
    steps: int = 200
    reject_patience: int = 6
    min_relative_improvement: float = 1.0e-4
    use_best_state_on_exit: bool = True
    inner_max_iterations: int = 40
    inner_method: str = "krylov"
    residual_tolerance: float = 1.0e-6
    backtracking_steps: int = 8
    polish_on_stagnation: bool = False
    polish_max_iterations: int = 40


@dataclass(frozen=True)
class TwoDFullyCoupledConfig:
    method: str = "pseudo_transient"
    tolerance: float = 1.0e-6
    accept_residual_inf: float = 1.0e-3
    max_iterations: int = 30
    include_axial_diffusion: bool = True
    initialization: TwoDFullyCoupledInitializationConfig = field(default_factory=TwoDFullyCoupledInitializationConfig)
    logging: TwoDFullyCoupledLoggingConfig = field(default_factory=TwoDFullyCoupledLoggingConfig)
    stagnation: TwoDFullyCoupledStagnationConfig = field(default_factory=TwoDFullyCoupledStagnationConfig)
    pseudo_transient: TwoDFullyCoupledPseudoTransientConfig = field(default_factory=TwoDFullyCoupledPseudoTransientConfig)


@dataclass(frozen=True)
class TwoDCinfConfig:
    fixed_rk_substeps_per_layer: int = 16
    fixed_newton_steps: int = 8
    fixed_global_lm_steps: int = 12
    gate_steepness: float = 8.0
    newton_damping: float = 0.65
    global_damping: float = 0.4
    lm_regularization: float = 1.0e-4
    global_regularization: float = 1.0e-3
    finite_difference_step: float = 1.0e-6
    jacobian_reuse_steps: int = 4
    coupled_layer_candidate_strategy: str = "top_two"
    coupled_layer_log_candidate_progress: bool = False
    coupled_layer_fail_fast: bool = False


@dataclass(frozen=True)
class TwoDNumericsConfig:
    basic: TwoDBasicConfig = field(default_factory=TwoDBasicConfig)
    solver: TwoDSolverSelectionConfig = field(default_factory=TwoDSolverSelectionConfig)
    cinf: TwoDCinfConfig = field(default_factory=TwoDCinfConfig)

    @property
    def method_of_lines(self) -> TwoDMethodOfLinesConfig:
        return self.solver.resolved_method_of_lines

    @property
    def coupled_layer(self) -> TwoDCoupledLayerConfig:
        return self.solver.resolved_coupled_layer

    @property
    def fully_coupled(self) -> TwoDFullyCoupledConfig:
        return self.solver.resolved_fully_coupled


@dataclass(frozen=True)
class Steady1DNumericsConfig:
    method: str = "BDF"
    print_progress: bool = True
    log_every_n_eval_points: int = 25


@dataclass(frozen=True)
class NumericsConfig:
    two_d: TwoDNumericsConfig = field(default_factory=TwoDNumericsConfig)
    steady_1d: Steady1DNumericsConfig = field(default_factory=Steady1DNumericsConfig)


# ---------------------------------------------------------------------------
# Outputs / which models to run
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OutputConfig:
    results_root: Path = Path("results")
    write_plots: bool = True
    run_2d: bool = True
    run_1d: bool = True
    requested_outputs: tuple[str, ...] = ("all",)
    run_folder_name: str | None = None
    two_d_radial_scale_factor: float = 3.0


@dataclass(frozen=True)
class SourceValidationConfig:
    enabled: bool = False
    source_name: str | None = None
    source_root: Path = Path("validation_sources")
    output_subdir: str = "source_validation"
    write_validation_plots: bool = True


# ---------------------------------------------------------------------------
# Optional Taylor-signature derivative study
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TaylorDifferentiationConfig:
    method: str = "jax"
    finite_difference_steps: tuple[float, ...] | None = None


@dataclass(frozen=True)
class TaylorExpansionConfig:
    max_order: int = 3
    evaluation_points: tuple[tuple[float, ...], ...] = (
        (2.2, 0.085, 20.5, 552.0, 502.0, 360.0),
        (1.8, 0.075, 19.5, 548.0, 498.0, 340.0),
        (2.5, 0.090, 21.0, 555.0, 505.0, 380.0),
    )
    variable_names: tuple[str, ...] = (
        "L_m",
        "D_m",
        "P_in_bar",
        "T_in_K",
        "T_wall_K",
        "h_wall_W_m2_K",
    )


@dataclass(frozen=True)
class TaylorStudyConfig:
    enabled: bool = False
    differentiation: TaylorDifferentiationConfig = field(default_factory=TaylorDifferentiationConfig)
    expansion: TaylorExpansionConfig = field(default_factory=TaylorExpansionConfig)


# ---------------------------------------------------------------------------
# Top-level workflow config (categorized)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReactorWorkflowConfig:
    inlet: InletConditions = field(default_factory=InletConditions)
    geometry: ReactorGeometryConfig = field(default_factory=ReactorGeometryConfig)
    cooling: CoolingConfig = field(default_factory=CoolingConfig)
    kinetics: KineticsConfig = field(default_factory=KineticsConfig)
    transport: TransportConfig = field(default_factory=TransportConfig)
    numerics: NumericsConfig = field(default_factory=NumericsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    source_validation: SourceValidationConfig = field(default_factory=SourceValidationConfig)
    taylor_study: TaylorStudyConfig = field(default_factory=TaylorStudyConfig)


__all__ = [
    "InletConditions",
    "ReactorGeometryConfig",
    "CoolingConfig",
    "TransportConfig",
    "KineticsConfig",
    "TwoDBasicConfig",
    "TwoDSolverSelectionConfig",
    "TwoDMethodOfLinesConfig",
    "TwoDCoupledLayerConfig",
    "TwoDFullyCoupledInitializationConfig",
    "TwoDFullyCoupledLoggingConfig",
    "TwoDFullyCoupledStagnationConfig",
    "TwoDFullyCoupledPseudoTransientConfig",
    "TwoDFullyCoupledConfig",
    "TwoDCinfConfig",
    "TwoDNumericsConfig",
    "Steady1DNumericsConfig",
    "NumericsConfig",
    "OutputConfig",
    "SourceValidationConfig",
    "TaylorDifferentiationConfig",
    "TaylorExpansionConfig",
    "TaylorStudyConfig",
    "ReactorWorkflowConfig",
]
