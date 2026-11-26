from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TwoDBasicNumerics:
    Nz: int = 128
    Nr: int = 48
    radial_discretization: str = "fvm"
    radial_stretch_power: float = 1.0  # Stage 10L, 1=uniform; >1 clusters near wall (transient only)


@dataclass(frozen=True)
class TwoDTransportNumerics:
    radial_species_diffusivity_m2_s: float = 2.0e-5
    axial_species_diffusivity_m2_s: float = 2.0e-5
    radial_thermal_conductivity_W_m_K: float = 0.55
    axial_thermal_conductivity_W_m_K: float = 0.55
    fully_coupled_include_axial_diffusion: bool = True


@dataclass(frozen=True)
class TwoDPhysicalFloorsNumerics:
    concentration_floor_mol_per_m3: float = 1.0e-14
    temperature_floor_K: float = 250.0
    pressure_floor_Pa: float = 1.0e4
    total_flow_floor_mol_per_s: float = 1.0e-12
    cinf_concentration_ceiling_mol_per_m3: float = 1.0e6
    cinf_temperature_ceiling_K: float = 2500.0
    cinf_pressure_ceiling_Pa: float = 1.0e8
    cinf_total_flow_ceiling_mol_per_s: float = 1.0e3


@dataclass(frozen=True)
class TwoDMethodOfLinesNumerics:
    mol_integration_mode: str = "ivp"
    axial_solver_method: str = "BDF"
    axial_solver_rtol: float = 1.0e-6
    axial_solver_atol: float = 1.0e-9
    axial_solver_max_step_m: float | None = None
    method_of_lines_print_progress: bool = True
    method_of_lines_log_every_n_eval_points: int = 8
    fixed_rk_substeps_per_layer: int = 16
    mol_retry_on_stiffness: bool = True


@dataclass(frozen=True)
class TwoDTransientMolNumerics:
    """True physical-time MOL settings (time in seconds, NOT axial position)."""
    t_start_s: float = 0.0
    t_end_s: float = 10.0
    n_time_outputs: int = 11
    time_solver_method: str = "BDF"
    time_solver_rtol: float = 1.0e-6
    time_solver_atol: float = 1.0e-8
    time_solver_max_step_s: float | None = None
    reaction_enabled: bool = True
    # choose frozen flow (compatibility) or evolving EOS/Ergun.
    flow_model: str = "frozen"  # "frozen" | "ergun_eos"
    # Ergun/EOS two-temperature only:
    # fixed_pressure: constant inlet/outlet pressure; inlet molar flow responds to state.
    # fixed_molar_flow: imposed feed molar flux; inlet pressure follows Ergun,
    #                   outlet pressure stays fixed; Danckwerts-like total-flux BC.
    inlet_flow_mode: str = "fixed_pressure"  # "fixed_pressure" | "fixed_molar_flow"
    energy_model: str = "legacy"  # "legacy" | "enthalpy" | "two_temperature"
    # gas and solid energy balances. H = h_gs*a_gs [W/m3-bed/K].
    gas_solid_heat_transfer_W_m3_K: float = 1.0e5
    # compare interface chemical-energy allocations.
    # internal: legacy internal-energy allocation (back-compatible).
    # enthalpy: species enter/leave gas at catalyst enthalpy h_i(T_s); the
    #            opposite energy is deposited in the catalyst. Relevant to an
    #            open catalytic packed bed; needs further pressure/flow tests.
    # donor_enthalpy: use h_i(Tg) for reactants leaving bulk gas,
    # h_i(Ts) for products entering from solid. Pressure accumulation is
    # audited through dH_g/dt - eps*dP/dt = dU_g/dt.
    reaction_energy_split: str = "internal"  # "internal" | "enthalpy" | "donor_enthalpy"
    initial_solid_temperature_K: float | None = None
    # optional quasi-steady Stefan-corrected gas-film limitation.
    mass_transfer_model: str = "none"  # "none" | "film"
    gas_solid_mass_transfer_m_s: float = 0.02  # used only in film mode
    # reduced-order spherical pellet effectiveness (not a pellet PDE).
    pellet_model: str = "none"  # "none" | "spherical_first_order" | "spherical_fvm"
    pellet_effective_diffusivity_m2_s: float = 1.0e-7
    pellet_fvm_radial_cells: int = 4  # small pilot grid; convergence required
    pellet_fvm_fast_kinetics: bool = True  # cache T/P-only terms per local solve
    pellet_fvm_fast_jacobian: bool = False  # optional structured local Jacobian
    pellet_fvm_warm_start: bool = False  # previous solution as initial iterate only
    # If None, infer P_out from inlet flow via isothermal Ergun estimate.
    outlet_pressure_Pa: float | None = None
    # Optional discontinuous step in the inlet mole fractions, at fixed T, P and u.
    inlet_step_time_s: float | None = None
    inlet_step_mole_fractions: dict[str, float] | None = None


@dataclass(frozen=True)
class TwoDFullyCoupledInitializationNumerics:
    fully_coupled_use_mol_initial_guess: bool = True
    fully_coupled_initial_guess_solver: str = "method_of_lines"
    fully_coupled_continuation_steps: int = 4
    fully_coupled_source_continuation_steps: int = 1


@dataclass(frozen=True)
class TwoDFullyCoupledPseudoTransientNumerics:
    fully_coupled_pseudo_dt_initial: float = 1.0e-3
    fully_coupled_pseudo_dt_max: float = 1.0e6
    fully_coupled_pseudo_dt_min: float = 1.0e-8
    fully_coupled_pseudo_dt_growth: float = 1.5
    fully_coupled_pseudo_dt_shrink: float = 0.25
    fully_coupled_pseudo_steps: int = 200
    fully_coupled_pseudo_reject_patience: int = 6
    fully_coupled_pseudo_min_relative_improvement: float = 1.0e-4
    fully_coupled_pseudo_use_best_state_on_exit: bool = True
    fully_coupled_inner_max_iterations: int = 40
    fully_coupled_pseudo_inner_method: str = "krylov"
    fully_coupled_residual_tolerance: float = 1.0e-6
    fully_coupled_pseudo_backtracking_steps: int = 8
    fully_coupled_pseudo_polish_on_stagnation: bool = False
    fully_coupled_pseudo_polish_max_iterations: int = 40


@dataclass(frozen=True)
class TwoDFullyCoupledStagnationNumerics:
    fully_coupled_stagnation_enabled: bool = True
    fully_coupled_stagnation_min_evaluations: int = 30
    fully_coupled_stagnation_patience_evaluations: int = 40
    fully_coupled_stagnation_relative_improvement: float = 1.0e-4


@dataclass(frozen=True)
class TwoDFullyCoupledLoggingNumerics:
    fully_coupled_residual_log_every_nfev: int = 5
    fully_coupled_print_residual_log: bool = True
    fully_coupled_write_residual_plot: bool = True


@dataclass(frozen=True)
class TwoDFullyCoupledNumerics:
    method: str = "krylov"
    tolerance: float = 1.0e-6
    accept_residual_inf: float = 1.0e-3
    max_iterations: int = 30
    initialization: TwoDFullyCoupledInitializationNumerics = field(default_factory=TwoDFullyCoupledInitializationNumerics)
    pseudo_transient: TwoDFullyCoupledPseudoTransientNumerics = field(default_factory=TwoDFullyCoupledPseudoTransientNumerics)
    stagnation: TwoDFullyCoupledStagnationNumerics = field(default_factory=TwoDFullyCoupledStagnationNumerics)
    logging: TwoDFullyCoupledLoggingNumerics = field(default_factory=TwoDFullyCoupledLoggingNumerics)


@dataclass(frozen=True)
class TwoDCoupledLayerNumerics:
    coupled_layer_print_progress: bool = True
    coupled_layer_log_every_n_layers: int = 8
    max_inner_substeps: int = 8
    nonlinearity_temperature_threshold_K_per_m: float = 5000.0
    nonlinearity_rate_ratio_threshold: float = 10.0
    fixed_newton_steps: int = 8
    cinf_coupled_layer_candidate_strategy: str = "top_two"
    cinf_coupled_layer_log_candidate_progress: bool = False
    cinf_coupled_layer_fail_fast: bool = False


@dataclass(frozen=True)
class TwoDCinfNumerics:
    fixed_global_lm_steps: int = 12
    cinf_gate_steepness: float = 8.0
    cinf_newton_damping: float = 0.65
    cinf_global_damping: float = 0.4
    cinf_lm_regularization: float = 1.0e-4
    cinf_global_regularization: float = 1.0e-3
    cinf_finite_difference_step: float = 1.0e-6
    cinf_jacobian_reuse_steps: int = 4


@dataclass(frozen=True)
class TwoDSolverNumerics:
    solver_type: str = "method_of_lines"
    algorithm_mode: str = "cinf"
    method_of_lines: TwoDMethodOfLinesNumerics = field(default_factory=TwoDMethodOfLinesNumerics)
    transient_mol: TwoDTransientMolNumerics = field(default_factory=TwoDTransientMolNumerics)
    fully_coupled: TwoDFullyCoupledNumerics = field(default_factory=TwoDFullyCoupledNumerics)
    coupled_layer: TwoDCoupledLayerNumerics = field(default_factory=TwoDCoupledLayerNumerics)
    cinf: TwoDCinfNumerics = field(default_factory=TwoDCinfNumerics)


__all__ = [
    "TwoDBasicNumerics",
    "TwoDCinfNumerics",
    "TwoDCoupledLayerNumerics",
    "TwoDFullyCoupledInitializationNumerics",
    "TwoDFullyCoupledLoggingNumerics",
    "TwoDFullyCoupledNumerics",
    "TwoDFullyCoupledPseudoTransientNumerics",
    "TwoDFullyCoupledStagnationNumerics",
    "TwoDMethodOfLinesNumerics",
    "TwoDTransientMolNumerics",
    "TwoDPhysicalFloorsNumerics",
    "TwoDSolverNumerics",
    "TwoDTransportNumerics",
]
