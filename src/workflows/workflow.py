from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from ..logging_io import ResultPaths, WorkflowRunReporter, configure_run_logger, write_json
from ..models.reactor_2d.full_methanation import (
    FullChemistry2DConfig,
    TwoDBasicNumerics,
    TwoDCinfNumerics,
    TwoDCoupledLayerNumerics,
    TwoDFullyCoupledInitializationNumerics,
    TwoDFullyCoupledLoggingNumerics,
    TwoDFullyCoupledNumerics,
    TwoDFullyCoupledPseudoTransientNumerics,
    TwoDFullyCoupledStagnationNumerics,
    TwoDMethodOfLinesNumerics,
    TwoDSolverNumerics,
    TwoDTransportNumerics,
)
from ..models.reactor_config import MethanationReactorParams
from ..validation import run_source_validation
from .workflow_config import ReactorWorkflowConfig
from .workflow_runtime import RequestedOutputSet, resolve_solver_family, resolve_solver_type_for_algorithm_mode
from .workflow_steps import run_one_d_workflow_step, run_taylor_study_step, run_two_d_workflow_step


if hasattr(np, "trapezoid"):
    _trapezoid_integral = np.trapezoid
else:
    _trapezoid_integral = np.trapz


def _build_2d_model_config(numerics, transport, *, solver_type: str, algorithm_mode: str) -> FullChemistry2DConfig:
    two_d = numerics.two_d
    basic = two_d.basic
    solver_choice = two_d.solver
    method_of_lines = solver_choice.resolved_method_of_lines
    coupled_layer = solver_choice.resolved_coupled_layer
    fully_coupled = solver_choice.resolved_fully_coupled
    cinf = two_d.cinf
    solver_family = resolve_solver_family(solver_type)
    solver_kwargs = {
        "solver_type": solver_type,
        "algorithm_mode": algorithm_mode,
    }

    if solver_family == "method_of_lines":
        solver_kwargs["method_of_lines"] = TwoDMethodOfLinesNumerics(
            axial_solver_method=method_of_lines.axial_solver_method,
            mol_integration_mode=method_of_lines.integration_mode,
            axial_solver_rtol=method_of_lines.axial_solver_rtol,
            axial_solver_atol=method_of_lines.axial_solver_atol,
            axial_solver_max_step_m=method_of_lines.axial_solver_max_step_m,
            method_of_lines_print_progress=method_of_lines.print_progress,
            method_of_lines_log_every_n_eval_points=method_of_lines.log_every_n_eval_points,
            fixed_rk_substeps_per_layer=cinf.fixed_rk_substeps_per_layer,
            mol_retry_on_stiffness=method_of_lines.retry_on_stiffness,
        )
    elif solver_family == "coupled_layer":
        solver_kwargs["coupled_layer"] = TwoDCoupledLayerNumerics(
            coupled_layer_print_progress=coupled_layer.print_progress,
            coupled_layer_log_every_n_layers=coupled_layer.log_every_n_layers,
            max_inner_substeps=coupled_layer.max_inner_substeps,
            nonlinearity_temperature_threshold_K_per_m=coupled_layer.nonlinearity_temperature_threshold_K_per_m,
            nonlinearity_rate_ratio_threshold=coupled_layer.nonlinearity_rate_ratio_threshold,
            fixed_newton_steps=cinf.fixed_newton_steps,
            cinf_coupled_layer_candidate_strategy=cinf.coupled_layer_candidate_strategy,
            cinf_coupled_layer_log_candidate_progress=cinf.coupled_layer_log_candidate_progress,
            cinf_coupled_layer_fail_fast=cinf.coupled_layer_fail_fast,
        )
    elif solver_family == "fully_coupled":
        solver_kwargs["fully_coupled"] = TwoDFullyCoupledNumerics(
            method=fully_coupled.method,
            tolerance=fully_coupled.tolerance,
            accept_residual_inf=fully_coupled.accept_residual_inf,
            max_iterations=fully_coupled.max_iterations,
            initialization=TwoDFullyCoupledInitializationNumerics(
                fully_coupled_use_mol_initial_guess=fully_coupled.initialization.use_mol_initial_guess,
                fully_coupled_initial_guess_solver=fully_coupled.initialization.initial_guess_solver,
                fully_coupled_continuation_steps=fully_coupled.initialization.continuation_steps,
                fully_coupled_source_continuation_steps=fully_coupled.initialization.source_continuation_steps,
            ),
            pseudo_transient=TwoDFullyCoupledPseudoTransientNumerics(
                fully_coupled_pseudo_dt_initial=fully_coupled.pseudo_transient.dt_initial,
                fully_coupled_pseudo_dt_max=fully_coupled.pseudo_transient.dt_max,
                fully_coupled_pseudo_dt_min=fully_coupled.pseudo_transient.dt_min,
                fully_coupled_pseudo_dt_growth=fully_coupled.pseudo_transient.dt_growth,
                fully_coupled_pseudo_dt_shrink=fully_coupled.pseudo_transient.dt_shrink,
                fully_coupled_pseudo_steps=fully_coupled.pseudo_transient.steps,
                fully_coupled_pseudo_reject_patience=fully_coupled.pseudo_transient.reject_patience,
                fully_coupled_pseudo_min_relative_improvement=fully_coupled.pseudo_transient.min_relative_improvement,
                fully_coupled_pseudo_use_best_state_on_exit=fully_coupled.pseudo_transient.use_best_state_on_exit,
                fully_coupled_inner_max_iterations=fully_coupled.pseudo_transient.inner_max_iterations,
                fully_coupled_pseudo_inner_method=fully_coupled.pseudo_transient.inner_method,
                fully_coupled_residual_tolerance=fully_coupled.pseudo_transient.residual_tolerance,
                fully_coupled_pseudo_backtracking_steps=fully_coupled.pseudo_transient.backtracking_steps,
                fully_coupled_pseudo_polish_on_stagnation=fully_coupled.pseudo_transient.polish_on_stagnation,
                fully_coupled_pseudo_polish_max_iterations=fully_coupled.pseudo_transient.polish_max_iterations,
            ),
            stagnation=TwoDFullyCoupledStagnationNumerics(
                fully_coupled_stagnation_enabled=fully_coupled.stagnation.enabled,
                fully_coupled_stagnation_min_evaluations=fully_coupled.stagnation.min_evaluations,
                fully_coupled_stagnation_patience_evaluations=fully_coupled.stagnation.patience_evaluations,
                fully_coupled_stagnation_relative_improvement=fully_coupled.stagnation.relative_improvement,
            ),
            logging=TwoDFullyCoupledLoggingNumerics(
                fully_coupled_residual_log_every_nfev=fully_coupled.logging.residual_log_every_nfev,
                fully_coupled_print_residual_log=fully_coupled.logging.print_residual_log,
                fully_coupled_write_residual_plot=fully_coupled.logging.write_residual_plot,
            ),
        )

    if solver_type.startswith("cinf_"):
        solver_kwargs["cinf"] = TwoDCinfNumerics(
            fixed_global_lm_steps=cinf.fixed_global_lm_steps,
            cinf_gate_steepness=cinf.gate_steepness,
            cinf_newton_damping=cinf.newton_damping,
            cinf_global_damping=cinf.global_damping,
            cinf_lm_regularization=cinf.lm_regularization,
            cinf_global_regularization=cinf.global_regularization,
            cinf_finite_difference_step=cinf.finite_difference_step,
            cinf_jacobian_reuse_steps=cinf.jacobian_reuse_steps,
        )

    return FullChemistry2DConfig(
        basic=TwoDBasicNumerics(
            Nz=basic.Nz,
            Nr=basic.Nr,
            radial_discretization=basic.radial_discretization,
        ),
        transport=TwoDTransportNumerics(
            axial_species_diffusivity_m2_s=transport.axial_species_diffusivity_m2_s,
            axial_thermal_conductivity_W_m_K=transport.axial_thermal_conductivity_W_m_K,
            fully_coupled_include_axial_diffusion=fully_coupled.include_axial_diffusion,
        ),
        solver=TwoDSolverNumerics(**solver_kwargs),
    )


def _active_numerics_metadata(numerics, transport, *, solver_family: str, selected_solver_type: str) -> dict:
    two_d_numerics = numerics.two_d
    basic = two_d_numerics.basic
    solver_choice = two_d_numerics.solver
    method_of_lines = solver_choice.resolved_method_of_lines
    coupled_layer = solver_choice.resolved_coupled_layer
    fully_coupled = solver_choice.resolved_fully_coupled
    cinf = two_d_numerics.cinf
    steady_1d_numerics = numerics.steady_1d
    two_d = {
        "basic": {
            "Nz": basic.Nz,
            "Nr": basic.Nr,
            "radial_discretization": basic.radial_discretization,
        },
        "transport": {
            "axial_species_diffusivity_m2_s": transport.axial_species_diffusivity_m2_s,
            "axial_thermal_conductivity_W_m_K": transport.axial_thermal_conductivity_W_m_K,
        },
        "solver": {
            "configured_type": solver_choice.solver_type,
            "family": solver_family,
            "selected_type": selected_solver_type,
            "algorithm_mode": solver_choice.algorithm_mode,
        },
    }

    if solver_family == "method_of_lines":
        two_d["method_of_lines"] = {
            "integration_mode": method_of_lines.integration_mode,
            "axial_solver_method": method_of_lines.axial_solver_method,
            "rtol": method_of_lines.axial_solver_rtol,
            "atol": method_of_lines.axial_solver_atol,
            "max_step_m": method_of_lines.axial_solver_max_step_m,
            "print_progress": method_of_lines.print_progress,
            "log_every_n_eval_points": method_of_lines.log_every_n_eval_points,
            "retry_on_stiffness": method_of_lines.retry_on_stiffness,
        }
    elif solver_family == "coupled_layer":
        two_d["coupled_layer"] = {
            "print_progress": coupled_layer.print_progress,
            "log_every_n_layers": coupled_layer.log_every_n_layers,
            "max_inner_substeps": coupled_layer.max_inner_substeps,
            "nonlinearity_temperature_threshold_K_per_m": coupled_layer.nonlinearity_temperature_threshold_K_per_m,
            "nonlinearity_rate_ratio_threshold": coupled_layer.nonlinearity_rate_ratio_threshold,
        }
    elif solver_family == "fully_coupled":
        fully_coupled_metadata = {
            "method": fully_coupled.method,
            "tolerance": fully_coupled.tolerance,
            "accept_residual_inf": fully_coupled.accept_residual_inf,
            "max_iterations": fully_coupled.max_iterations,
            "include_axial_diffusion": fully_coupled.include_axial_diffusion,
            "initialization": {
                "use_mol_initial_guess": fully_coupled.initialization.use_mol_initial_guess,
                "initial_guess_solver": fully_coupled.initialization.initial_guess_solver,
                "continuation_steps": fully_coupled.initialization.continuation_steps,
                "source_continuation_steps": fully_coupled.initialization.source_continuation_steps,
            },
            "logging": {
                "residual_log_every_nfev": fully_coupled.logging.residual_log_every_nfev,
                "print_residual_log": fully_coupled.logging.print_residual_log,
                "write_residual_plot": fully_coupled.logging.write_residual_plot,
            },
        }
        if fully_coupled.method == "pseudo_transient":
            fully_coupled_metadata["pseudo_transient"] = {
                "dt_initial": fully_coupled.pseudo_transient.dt_initial,
                "dt_max": fully_coupled.pseudo_transient.dt_max,
                "dt_min": fully_coupled.pseudo_transient.dt_min,
                "dt_growth": fully_coupled.pseudo_transient.dt_growth,
                "dt_shrink": fully_coupled.pseudo_transient.dt_shrink,
                "steps": fully_coupled.pseudo_transient.steps,
                "reject_patience": fully_coupled.pseudo_transient.reject_patience,
                "min_relative_improvement": fully_coupled.pseudo_transient.min_relative_improvement,
                "use_best_state_on_exit": fully_coupled.pseudo_transient.use_best_state_on_exit,
                "inner_max_iterations": fully_coupled.pseudo_transient.inner_max_iterations,
                "inner_method": fully_coupled.pseudo_transient.inner_method,
                "residual_tolerance": fully_coupled.pseudo_transient.residual_tolerance,
                "backtracking_steps": fully_coupled.pseudo_transient.backtracking_steps,
                "polish_on_stagnation": fully_coupled.pseudo_transient.polish_on_stagnation,
                "polish_max_iterations": fully_coupled.pseudo_transient.polish_max_iterations,
            }
        two_d["fully_coupled"] = fully_coupled_metadata

    if selected_solver_type.startswith("cinf_"):
        cinf_metadata = {
            "gate_steepness": cinf.gate_steepness,
            "newton_damping": cinf.newton_damping,
        }
        if solver_family == "method_of_lines":
            cinf_metadata["fixed_rk_substeps_per_layer"] = cinf.fixed_rk_substeps_per_layer
        elif solver_family == "coupled_layer":
            cinf_metadata.update(
                {
                    "fixed_newton_steps": cinf.fixed_newton_steps,
                    "coupled_layer_candidate_strategy": cinf.coupled_layer_candidate_strategy,
                    "coupled_layer_log_candidate_progress": cinf.coupled_layer_log_candidate_progress,
                    "coupled_layer_fail_fast": cinf.coupled_layer_fail_fast,
                }
            )
        elif solver_family == "fully_coupled":
            cinf_metadata.update(
                {
                    "fixed_global_lm_steps": cinf.fixed_global_lm_steps,
                    "global_damping": cinf.global_damping,
                    "lm_regularization": cinf.lm_regularization,
                    "global_regularization": cinf.global_regularization,
                    "finite_difference_step": cinf.finite_difference_step,
                    "jacobian_reuse_steps": cinf.jacobian_reuse_steps,
                }
            )
        two_d["cinf"] = cinf_metadata

    return {
        "two_d": two_d,
        "steady_1d": {
            "method": steady_1d_numerics.method,
            "print_progress": steady_1d_numerics.print_progress,
            "log_every_n_eval_points": steady_1d_numerics.log_every_n_eval_points,
        },
    }


def _prune_empty_directories(root: Path) -> None:
    all_dirs = [path for path in root.rglob("*") if path.is_dir()]
    all_dirs.sort(key=lambda path: len(path.parts), reverse=True)
    for directory in all_dirs:
        try:
            if not any(directory.iterdir()):
                directory.rmdir()
        except OSError:
            continue


def run_reactor_workflow(config: ReactorWorkflowConfig, *, workflow_name: str | None = None):
    geometry = config.geometry
    numerics = config.numerics
    transport = config.transport
    output = config.output
    output_selector = RequestedOutputSet.from_names(output.requested_outputs)

    # Each run goes into a fresh timestamped subfolder so previous results are
    # never overwritten and a "latest" folder is easy to find.  When available,
    # include workflow_name in the folder hierarchy.
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    base_root = Path(output.results_root)
    if workflow_name:
        if base_root.name != workflow_name:
            base_root = base_root / workflow_name
    run_root = base_root / (output.run_folder_name or timestamp)
    paths = ResultPaths(run_root)
    paths.ensure_directories()
    log = configure_run_logger(paths.run_log)
    reporter = WorkflowRunReporter(
        logger=log,
        event_log_path=paths.workflow_event_log_jsonl,
        summary_path=paths.workflow_summary_json,
    )
    log.info("Run folder: %s", run_root.resolve())
    reporter.info("Run folder prepared", run_root=str(run_root.resolve()), workflow_name=workflow_name or "")

    params = MethanationReactorParams.from_workflow_blocks(
        config.inlet, geometry, config.cooling, config.kinetics
    )
    length_m = geometry.length_m
    diameter_m = geometry.diameter_m

    with reporter.section("Workflow configuration"):
        reporter.metric_sections(
            "Reactor configuration",
            {
                "Inlet": {
                    "pressure [bar]": config.inlet.pressure_bar,
                    "temperature [K]": config.inlet.temperature_K,
                    "total molar flow [mol/s]": config.inlet.total_molar_flow_mol_per_s,
                },
                "Inlet composition": {
                    "mole fractions [-]": params.inlet_mole_fractions(),
                },
                "Geometry": {
                    "length [m]": length_m,
                    "diameter [m]": diameter_m,
                    "bed porosity [-]": geometry.bed_porosity,
                    "particle diameter [m]": geometry.particle_diameter_m,
                },
                "Cooling": {
                    "wall temperature [K]": config.cooling.wall_temperature_K,
                    "wall heat transfer [W/m2/K]": config.cooling.wall_heat_transfer_W_per_m2_K,
                },
                "Kinetics": {
                    "model name [-]": config.kinetics.model_name,
                    "k0 [mol/m3/s/atm^order]": config.kinetics.pre_exponential_mol_per_m3_s_atm_order,
                    "activation energy [J/mol]": config.kinetics.activation_energy_J_per_mol,
                    "reaction order [-]": config.kinetics.reaction_order,
                    "reversible [-]": config.kinetics.reversible,
                },
            },
        )
    two_d = numerics.two_d
    basic = two_d.basic
    solver_choice = two_d.solver
    method_of_lines = solver_choice.resolved_method_of_lines
    fully_coupled = solver_choice.resolved_fully_coupled
    steady_1d_numerics = numerics.steady_1d

    base_two_d_solver_type = resolve_solver_family(solver_choice.solver_type)
    selected_two_d_solver_type = resolve_solver_type_for_algorithm_mode(solver_choice.solver_type, solver_choice.algorithm_mode)
    case_modes = ("normal", "cinf")
    case_matrix: dict[str, dict[str, object]] = {}
    for mode in case_modes:
        case_solver_type = resolve_solver_type_for_algorithm_mode(solver_choice.solver_type, mode)
        case_solver_family = resolve_solver_family(case_solver_type)
        case_matrix[mode] = {
            "algorithm mode [-]": mode,
            "solver type [-]": case_solver_type,
            "solver family [-]": case_solver_family,
            "method [-]": case_solver_family,
            "submethod [-]": fully_coupled.method if case_solver_family == "fully_coupled" else "n/a",
        }

    reporter.metric_sections("2D algorithm cases", case_matrix)
    runtime_sections = {
        "Solver": {
            "2D grid Nz [-]": basic.Nz,
            "2D grid Nr [-]": basic.Nr,
            "2D radial discretization [-]": basic.radial_discretization,
            "2D solver family [-]": base_two_d_solver_type,
            "2D selected solver [-]": selected_two_d_solver_type,
            "1D solver [-]": steady_1d_numerics.method,
        },
        "Transport": {
            "axial species diffusivity [m2/s]": transport.axial_species_diffusivity_m2_s,
            "axial thermal conductivity [W/m/K]": transport.axial_thermal_conductivity_W_m_K,
        },
    }
    if selected_two_d_solver_type == "fully_coupled":
        runtime_sections["Fully coupled"] = {
            "method [-]": fully_coupled.method,
            "initial guess solver [-]": fully_coupled.initialization.initial_guess_solver,
            "use MOL initial guess [-]": fully_coupled.initialization.use_mol_initial_guess,
            "continuation steps [-]": fully_coupled.initialization.continuation_steps,
            "source continuation steps [-]": fully_coupled.initialization.source_continuation_steps,
            "accept residual inf [-]": fully_coupled.accept_residual_inf,
        }
    reporter.metric_sections("Runtime numerics", runtime_sections)

    full_2d_cinf = None
    full_2d_normal = None
    full_2d_summary = None
    failed_two_d_cases: dict[str, str] = {}
    if output.run_2d:
        two_d_step = run_two_d_workflow_step(
            solver_choice=solver_choice,
            numerics=numerics,
            transport=transport,
            output=output,
            params=params,
            length_m=length_m,
            diameter_m=diameter_m,
            paths=paths,
            output_selector=output_selector,
            reporter=reporter,
            build_2d_model_config=_build_2d_model_config,
            solver_type_for_algorithm_mode=resolve_solver_type_for_algorithm_mode,
            trapezoid_integral=_trapezoid_integral,
        )
        full_2d_cinf = two_d_step.full_2d_cinf
        full_2d_normal = two_d_step.full_2d_normal
        full_2d_summary = two_d_step.summary
        failed_two_d_cases = two_d_step.failed_cases

    steady_1d_result = None
    full_1d_summary = None
    if output.run_1d:
        one_d_step = run_one_d_workflow_step(
            output=output,
            steady_1d_numerics=steady_1d_numerics,
            params=params,
            length_m=length_m,
            diameter_m=diameter_m,
            paths=paths,
            output_selector=output_selector,
            reporter=reporter,
            full_2d_cinf=full_2d_cinf,
            full_2d_normal=full_2d_normal,
            solver_choice=solver_choice,
            trapezoid_integral=_trapezoid_integral,
        )
        steady_1d_result = one_d_step.result
        full_1d_summary = one_d_step.summary

    if full_2d_summary is not None and full_1d_summary is not None:
        reporter.metric_group(
            "2D vs 1D consistency",
            {
                "CO2 conversion gap dX [-]": full_2d_summary["outlet_CO2_conversion"] - full_1d_summary["outlet_CO2_conversion"],
                "2D centerline axial mean temperature [K]": full_2d_summary["axial_mean_temperature_centerline_K"],
                "1D axial mean temperature [K]": full_1d_summary["axial_mean_temperature_K"],
            },
        )

    source_validation_outputs = None
    source_validation = config.source_validation
    if source_validation.enabled:
        if not output.run_2d:
            log.warning("Source validation requested but 2D run is disabled; skipping source validation.")
        elif not source_validation.source_name:
            log.warning("Source validation requested but no source_name configured; skipping source validation.")
        else:
            with reporter.section("Source validation", source_name=source_validation.source_name):
                source_validation_outputs = run_source_validation(
                    run_dir=run_root,
                    source_name=source_validation.source_name,
                    source_root=source_validation.source_root,
                    output_subdir=source_validation.output_subdir,
                    write_validation_plots=source_validation.write_validation_plots,
                    kinetics_model_name=config.kinetics.model_name,
                )
                reporter.info(
                    "Source validation generated",
                    source_name=source_validation.source_name,
                    output_dir=str(run_root / "data" / "comparison" / source_validation.output_subdir / source_validation.source_name),
                )

    metadata = {
        "description": "Full-chemistry CO2 methanation reactor run using code-defined workflow settings.",
        "run_root": str(run_root),
        "inlet": {
            "pressure_bar": config.inlet.pressure_bar,
            "temperature_K": config.inlet.temperature_K,
            "total_molar_flow_mol_per_s": config.inlet.total_molar_flow_mol_per_s,
            "mole_fractions": params.inlet_mole_fractions(),
        },
        "geometry": {
            "L_m": length_m,
            "D_m": diameter_m,
            "bed_porosity": geometry.bed_porosity,
            "particle_diameter_m": geometry.particle_diameter_m,
        },
        "cooling": {
            "T_wall_K": config.cooling.wall_temperature_K,
            "h_wall_W_per_m2_K": config.cooling.wall_heat_transfer_W_per_m2_K,
        },
        "kinetics": {
            "k0_mol_per_m3_s_atm_order": config.kinetics.pre_exponential_mol_per_m3_s_atm_order,
            "activation_energy_J_per_mol": config.kinetics.activation_energy_J_per_mol,
            "reaction_order": config.kinetics.reaction_order,
            "reversible": config.kinetics.reversible,
            "catalyst_density_kg_per_m3": config.kinetics.catalyst_density_kg_per_m3,
            "model_name": config.kinetics.model_name,
            "zhang_apply_author_scaling": config.kinetics.zhang_apply_author_scaling,
            "zhang_temperature_override_K": config.kinetics.zhang_temperature_override_K,
        },
        "numerics": _active_numerics_metadata(
            numerics,
            transport,
            solver_family=base_two_d_solver_type,
            selected_solver_type=selected_two_d_solver_type,
        ),
        "source_validation": {
            "enabled": source_validation.enabled,
            "source_name": source_validation.source_name,
            "source_root": str(source_validation.source_root),
            "output_subdir": source_validation.output_subdir,
            "write_validation_plots": source_validation.write_validation_plots,
        },
        "parameters": params.to_dict(),
        "full_2d": full_2d_summary,
        "full_1d": full_1d_summary,
    }

    if output.run_2d and failed_two_d_cases:
        metadata["two_d_failed_cases"] = failed_two_d_cases

    if source_validation_outputs is not None:
        metadata["source_validation_outputs"] = {key: str(value) for key, value in source_validation_outputs.items()}

    if config.taylor_study.enabled and output.run_2d:
        taylor_step = run_taylor_study_step(
            config=config,
            solver_choice=solver_choice,
            numerics=numerics,
            transport=transport,
            params=params,
            length_m=length_m,
            diameter_m=diameter_m,
            output_selector=output_selector,
            reporter=reporter,
            run_root=run_root,
            build_2d_model_config=_build_2d_model_config,
            solver_type_for_algorithm_mode=resolve_solver_type_for_algorithm_mode,
        )
        if taylor_step.csv_path is not None:
            metadata["taylor_validation_csv"] = str(taylor_step.csv_path)

    output_paths = {
        "two_d_axial_cinf_csv": paths.two_d_axial_cinf_csv,
        "two_d_axial_hard_csv": paths.two_d_axial_hard_csv,
        "two_d_axial_normal_csv": paths.two_d_axial_normal_csv,
        "two_d_diagnostics_csv": paths.two_d_diagnostics_csv,
        "two_d_fully_coupled_residual_csv": paths.two_d_fully_coupled_residual_csv,
        "two_d_fully_coupled_residual_plot": paths.two_d_fully_coupled_residual_plot,
        "two_d_validation_axial_centerline_csv": paths.two_d_validation_axial_centerline_csv,
        "two_d_validation_radial_peak_csv": paths.two_d_validation_radial_peak_csv,
        "two_d_validation_radial_outlet_csv": paths.two_d_validation_radial_outlet_csv,
        "one_d_axial_csv": paths.one_d_axial_csv,
        "two_d_fields_plot": paths.two_d_fields_png,
        "two_d_cinf_vs_hard_plot": paths.two_d_cinf_vs_hard_png,
        "two_d_cinf_vs_normal_plot": paths.two_d_cinf_vs_normal_png,
        "two_d_condition_plot": paths.two_d_condition_plot,
        "two_d_vs_one_d_plot": paths.two_d_vs_one_d_png,
        "one_d_summary_plot": paths.one_d_summary_png,
        "one_d_species_plot": paths.one_d_species_png,
        "workflow_event_log_jsonl": paths.workflow_event_log_jsonl,
        "workflow_summary_json": paths.workflow_summary_json,
    }
    metadata["outputs"] = {
        key: str(path)
        for key, path in output_paths.items()
        if key.startswith("workflow_") or output_selector.includes(key)
    }
    write_json(paths.metadata_json, metadata)
    reporter.artifact(name="workflow_event_log_jsonl", path=paths.workflow_event_log_jsonl, category="log")
    reporter.artifact(name="workflow_summary_json", path=paths.workflow_summary_json, category="report")
    reporter.artifact(name="metadata_json", path=paths.metadata_json, category="metadata")
    reporter.artifact(name="run_log", path=paths.run_log, category="log")
    reporter.finalize(metadata=metadata)
    log.info("Saved metadata: %s", paths.metadata_json)
    log.info("Saved log: %s", paths.run_log)
    _prune_empty_directories(run_root)
    return metadata


__all__ = ["ReactorWorkflowConfig", "run_reactor_workflow"]
