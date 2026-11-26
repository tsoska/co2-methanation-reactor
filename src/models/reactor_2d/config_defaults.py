from __future__ import annotations

from .numerics_config import (
    TwoDBasicNumerics,
    TwoDCinfNumerics,
    TwoDCoupledLayerNumerics,
    TwoDFullyCoupledInitializationNumerics,
    TwoDFullyCoupledLoggingNumerics,
    TwoDFullyCoupledNumerics,
    TwoDFullyCoupledPseudoTransientNumerics,
    TwoDFullyCoupledStagnationNumerics,
    TwoDMethodOfLinesNumerics,
    TwoDTransientMolNumerics,
    TwoDPhysicalFloorsNumerics,
    TwoDSolverNumerics,
    TwoDTransportNumerics,
)


BASIC_DEFAULTS = {
    "Nz": 128,
    "Nr": 48,
    "radial_discretization": "fvm",
    "radial_stretch_power": 1.0,
}

SOLVER_DEFAULTS = {
    "solver_type": "method_of_lines",
    "algorithm_mode": "cinf",
}

TRANSPORT_DEFAULTS = {
    "radial_species_diffusivity_m2_s": 2.0e-5,
    "axial_species_diffusivity_m2_s": 2.0e-5,
    "radial_thermal_conductivity_W_m_K": 0.55,
    "axial_thermal_conductivity_W_m_K": 0.55,
    "fully_coupled_include_axial_diffusion": True,
}

FLOORS_DEFAULTS = {
    "concentration_floor_mol_per_m3": 1.0e-14,
    "temperature_floor_K": 250.0,
    "pressure_floor_Pa": 1.0e4,
    "total_flow_floor_mol_per_s": 1.0e-12,
    "cinf_concentration_ceiling_mol_per_m3": 1.0e6,
    "cinf_temperature_ceiling_K": 2500.0,
    "cinf_pressure_ceiling_Pa": 1.0e8,
    "cinf_total_flow_ceiling_mol_per_s": 1.0e3,
}

METHOD_OF_LINES_DEFAULTS = {
    "axial_solver_method": "BDF",
    "mol_integration_mode": "ivp",
    "axial_solver_rtol": 1.0e-6,
    "axial_solver_atol": 1.0e-9,
    "axial_solver_max_step_m": None,
    "method_of_lines_print_progress": True,
    "method_of_lines_log_every_n_eval_points": 8,
    "fixed_rk_substeps_per_layer": 16,
    "mol_retry_on_stiffness": True,
}

TRANSIENT_MOL_DEFAULTS = {
    "t_start_s": 0.0,
    "t_end_s": 10.0,
    "n_time_outputs": 11,
    "time_solver_method": "BDF",
    "time_solver_rtol": 1.0e-6,
    "time_solver_atol": 1.0e-8,
    "time_solver_max_step_s": None,
    "reaction_enabled": True,
    "flow_model": "frozen",
    "inlet_flow_mode": "fixed_pressure",
    "energy_model": "legacy",
    "gas_solid_heat_transfer_W_m3_K": 1.0e5,
    "reaction_energy_split": "internal",
    "initial_solid_temperature_K": None,
    "mass_transfer_model": "none",
    "gas_solid_mass_transfer_m_s": 0.02,
    "pellet_model": "none",
    "pellet_effective_diffusivity_m2_s": 1.0e-7,
    "pellet_fvm_radial_cells": 4,
    "pellet_fvm_fast_kinetics": True,
    "pellet_fvm_fast_jacobian": False,
    "pellet_fvm_warm_start": False,
    "outlet_pressure_Pa": None,
    "inlet_step_time_s": None,
    "inlet_step_mole_fractions": None,
}

COUPLED_LAYER_DEFAULTS = {
    "coupled_layer_print_progress": True,
    "coupled_layer_log_every_n_layers": 8,
    "max_inner_substeps": 8,
    "nonlinearity_temperature_threshold_K_per_m": 5000.0,
    "nonlinearity_rate_ratio_threshold": 10.0,
    "fixed_newton_steps": 8,
    "cinf_coupled_layer_candidate_strategy": "top_two",
    "cinf_coupled_layer_log_candidate_progress": False,
    "cinf_coupled_layer_fail_fast": False,
}

FULLY_COUPLED_DEFAULTS = {
    "fully_coupled_method": "pseudo_transient",
    "fully_coupled_tolerance": 1.0e-6,
    "fully_coupled_accept_residual_inf": 1.0e-3,
    "fully_coupled_max_iterations": 30,
    "fully_coupled_use_mol_initial_guess": True,
    "fully_coupled_initial_guess_solver": "method_of_lines",
    "fully_coupled_continuation_steps": 4,
    "fully_coupled_source_continuation_steps": 1,
    "fully_coupled_residual_log_every_nfev": 5,
    "fully_coupled_print_residual_log": True,
    "fully_coupled_write_residual_plot": True,
    "fully_coupled_stagnation_enabled": True,
    "fully_coupled_stagnation_min_evaluations": 30,
    "fully_coupled_stagnation_patience_evaluations": 40,
    "fully_coupled_stagnation_relative_improvement": 1.0e-4,
    "fully_coupled_pseudo_dt_initial": 1.0e-3,
    "fully_coupled_pseudo_dt_max": 1.0e6,
    "fully_coupled_pseudo_dt_min": 1.0e-8,
    "fully_coupled_pseudo_dt_growth": 1.5,
    "fully_coupled_pseudo_dt_shrink": 0.25,
    "fully_coupled_pseudo_steps": 200,
    "fully_coupled_pseudo_reject_patience": 6,
    "fully_coupled_pseudo_min_relative_improvement": 1.0e-4,
    "fully_coupled_pseudo_use_best_state_on_exit": True,
    "fully_coupled_inner_max_iterations": 40,
    "fully_coupled_residual_tolerance": 1.0e-6,
    "fully_coupled_pseudo_inner_method": "krylov",
    "fully_coupled_pseudo_backtracking_steps": 8,
    "fully_coupled_pseudo_polish_on_stagnation": False,
    "fully_coupled_pseudo_polish_max_iterations": 40,
}

CINF_DEFAULTS = {
    "fixed_global_lm_steps": 12,
    "cinf_gate_steepness": 8.0,
    "cinf_newton_damping": 0.65,
    "cinf_global_damping": 0.4,
    "cinf_lm_regularization": 1.0e-4,
    "cinf_global_regularization": 1.0e-3,
    "cinf_finite_difference_step": 1.0e-6,
    "cinf_jacobian_reuse_steps": 4,
}


def _consume_defaults(flat_values: dict[str, object], defaults: dict[str, object]) -> dict[str, object]:
    consumed = {}
    for name, default in defaults.items():
        consumed[name] = flat_values.pop(name, default)
    return consumed


def build_numerics_groups_from_flat(flat_values: dict[str, object]) -> tuple[
    TwoDBasicNumerics,
    TwoDTransportNumerics,
    TwoDPhysicalFloorsNumerics,
    TwoDSolverNumerics,
]:
    values = dict(flat_values)

    basic_values = _consume_defaults(values, BASIC_DEFAULTS)
    solver_values = _consume_defaults(values, SOLVER_DEFAULTS)
    transport_values = _consume_defaults(values, TRANSPORT_DEFAULTS)
    floors_values = _consume_defaults(values, FLOORS_DEFAULTS)
    method_of_lines_values = _consume_defaults(values, METHOD_OF_LINES_DEFAULTS)
    transient_mol_values = _consume_defaults(values, TRANSIENT_MOL_DEFAULTS)
    coupled_layer_values = _consume_defaults(values, COUPLED_LAYER_DEFAULTS)
    fully_coupled_values = _consume_defaults(values, FULLY_COUPLED_DEFAULTS)
    cinf_values = _consume_defaults(values, CINF_DEFAULTS)

    if values:
        unknown = ", ".join(sorted(values))
        raise TypeError(f"Unknown FullChemistry2DConfig flat override(s): {unknown}")

    basic = TwoDBasicNumerics(**basic_values)
    transport = TwoDTransportNumerics(**transport_values)
    floors = TwoDPhysicalFloorsNumerics(**floors_values)
    solver = TwoDSolverNumerics(
        solver_type=solver_values["solver_type"],
        algorithm_mode=solver_values["algorithm_mode"],
        method_of_lines=TwoDMethodOfLinesNumerics(**method_of_lines_values),
        transient_mol=TwoDTransientMolNumerics(**transient_mol_values),
        fully_coupled=TwoDFullyCoupledNumerics(
            method=fully_coupled_values["fully_coupled_method"],
            tolerance=fully_coupled_values["fully_coupled_tolerance"],
            accept_residual_inf=fully_coupled_values["fully_coupled_accept_residual_inf"],
            max_iterations=fully_coupled_values["fully_coupled_max_iterations"],
            initialization=TwoDFullyCoupledInitializationNumerics(
                fully_coupled_use_mol_initial_guess=fully_coupled_values["fully_coupled_use_mol_initial_guess"],
                fully_coupled_initial_guess_solver=fully_coupled_values["fully_coupled_initial_guess_solver"],
                fully_coupled_continuation_steps=fully_coupled_values["fully_coupled_continuation_steps"],
                fully_coupled_source_continuation_steps=fully_coupled_values["fully_coupled_source_continuation_steps"],
            ),
            pseudo_transient=TwoDFullyCoupledPseudoTransientNumerics(
                fully_coupled_pseudo_dt_initial=fully_coupled_values["fully_coupled_pseudo_dt_initial"],
                fully_coupled_pseudo_dt_max=fully_coupled_values["fully_coupled_pseudo_dt_max"],
                fully_coupled_pseudo_dt_min=fully_coupled_values["fully_coupled_pseudo_dt_min"],
                fully_coupled_pseudo_dt_growth=fully_coupled_values["fully_coupled_pseudo_dt_growth"],
                fully_coupled_pseudo_dt_shrink=fully_coupled_values["fully_coupled_pseudo_dt_shrink"],
                fully_coupled_pseudo_steps=fully_coupled_values["fully_coupled_pseudo_steps"],
                fully_coupled_pseudo_reject_patience=fully_coupled_values["fully_coupled_pseudo_reject_patience"],
                fully_coupled_pseudo_min_relative_improvement=fully_coupled_values["fully_coupled_pseudo_min_relative_improvement"],
                fully_coupled_pseudo_use_best_state_on_exit=fully_coupled_values["fully_coupled_pseudo_use_best_state_on_exit"],
                fully_coupled_inner_max_iterations=fully_coupled_values["fully_coupled_inner_max_iterations"],
                fully_coupled_pseudo_inner_method=fully_coupled_values["fully_coupled_pseudo_inner_method"],
                fully_coupled_residual_tolerance=fully_coupled_values["fully_coupled_residual_tolerance"],
                fully_coupled_pseudo_backtracking_steps=fully_coupled_values["fully_coupled_pseudo_backtracking_steps"],
                fully_coupled_pseudo_polish_on_stagnation=fully_coupled_values["fully_coupled_pseudo_polish_on_stagnation"],
                fully_coupled_pseudo_polish_max_iterations=fully_coupled_values["fully_coupled_pseudo_polish_max_iterations"],
            ),
            stagnation=TwoDFullyCoupledStagnationNumerics(
                fully_coupled_stagnation_enabled=fully_coupled_values["fully_coupled_stagnation_enabled"],
                fully_coupled_stagnation_min_evaluations=fully_coupled_values["fully_coupled_stagnation_min_evaluations"],
                fully_coupled_stagnation_patience_evaluations=fully_coupled_values["fully_coupled_stagnation_patience_evaluations"],
                fully_coupled_stagnation_relative_improvement=fully_coupled_values["fully_coupled_stagnation_relative_improvement"],
            ),
            logging=TwoDFullyCoupledLoggingNumerics(
                fully_coupled_residual_log_every_nfev=fully_coupled_values["fully_coupled_residual_log_every_nfev"],
                fully_coupled_print_residual_log=fully_coupled_values["fully_coupled_print_residual_log"],
                fully_coupled_write_residual_plot=fully_coupled_values["fully_coupled_write_residual_plot"],
            ),
        ),
        coupled_layer=TwoDCoupledLayerNumerics(**coupled_layer_values),
        cinf=TwoDCinfNumerics(**cinf_values),
    )
    return basic, transport, floors, solver


__all__ = [
    "build_numerics_groups_from_flat",
]
