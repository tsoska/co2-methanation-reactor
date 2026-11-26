from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import warnings
from typing import Any, Callable

import numpy as np

from ..logging_io import write_csv
from ..logging_io.workflow_reporting import WorkflowRunReporter
from ..models.reactor_2d.diagnostics import diagnostics_rows
from ..numerics.differentiation import derivative_tensors, taylor_validation_rows, validate_taylor_at_points
from ..plotting import (
    save_condition_number_profiles,
    save_full_2d_methanation_axial_profiles,
    save_full_2d_methanation_fields,
    save_full_2d_vs_steady_1d_methanation,
    save_methanation_1d_summary,
    save_steady_1d_species_profiles,
)
from ..main.run_1d_case import run_full_1d_case
from ..main.run_2d_case import run_full_2d_case
from .workflow_runtime import RequestedOutputSet
from .workflow_utils import (
    full_1d_rows,
    full_2d_axial_centerline_validation_rows,
    full_2d_radial_validation_rows,
    full_2d_rows,
    fully_coupled_residual_rows,
    save_fully_coupled_residual_convergence_plot,
    summarize_1d_result,
    summarize_2d_result,
    taylor_outputs,
)


@dataclass(frozen=True)
class TwoDWorkflowStepResult:
    full_2d_cinf: Any | None
    full_2d_normal: Any | None
    selected_2d: Any | None
    summary: dict[str, float] | None
    failed_cases: dict[str, str]


@dataclass(frozen=True)
class OneDWorkflowStepResult:
    result: Any | None
    summary: dict[str, Any] | None


@dataclass(frozen=True)
class TaylorWorkflowStepResult:
    csv_path: Path | None


@dataclass(frozen=True)
class TaylorModelEvaluator:
    params: Any
    numerics: Any
    transport: Any
    length_m: float
    diameter_m: float
    solver_type: str
    algorithm_mode: str
    build_2d_model_config: Callable[..., Any]

    def __call__(self, x):
        candidate_params = replace(
            self.params,
            P0=float(x[2]) * 1.0e5,
            T0=float(x[3]),
            T_cool=float(x[4]),
            h_wall=float(x[5]),
        )
        candidate = run_full_2d_case(
            candidate_params,
            float(x[0]),
            float(x[1]),
            config_2d=self.build_2d_model_config(
                self.numerics,
                self.transport,
                solver_type=self.solver_type,
                algorithm_mode=self.algorithm_mode,
            ),
        )
        return taylor_outputs(candidate)


def run_two_d_workflow_step(
    *,
    solver_choice,
    numerics,
    transport,
    output,
    params,
    length_m: float,
    diameter_m: float,
    paths,
    output_selector: RequestedOutputSet,
    reporter: WorkflowRunReporter,
    build_2d_model_config: Callable[..., Any],
    solver_type_for_algorithm_mode: Callable[[str, str], str],
    trapezoid_integral,
):
    full_2d_cinf = None
    full_2d_normal = None
    selected_2d = None
    summary = None
    failed_two_d_cases: dict[str, str] = {}

    selected_algorithm_mode = "cinf" if solver_choice.algorithm_mode == "cinf" else "normal"
    selected_algorithm_modes = [selected_algorithm_mode]
    solved_two_d_cases: dict[str, Any] = {}

    with reporter.section("2-D workflow", selected_algorithm_mode=selected_algorithm_mode):
        for algorithm_mode in selected_algorithm_modes:
            solver_type = solver_type_for_algorithm_mode(solver_choice.solver_type, algorithm_mode)
            with reporter.section(
                "2-D solve",
                algorithm_mode=algorithm_mode,
                solver_type=solver_type,
            ):
                try:
                    with warnings.catch_warnings():
                        if algorithm_mode != solver_choice.algorithm_mode:
                            warnings.simplefilter("ignore", RuntimeWarning)
                        config_2d = build_2d_model_config(
                            numerics,
                            transport,
                            solver_type=solver_type,
                            algorithm_mode=algorithm_mode,
                        )
                        solved_two_d_cases[algorithm_mode] = run_full_2d_case(
                            params,
                            length_m,
                            diameter_m,
                            config_2d=config_2d,
                        )
                    reporter.info("2-D solve completed", algorithm_mode=algorithm_mode)
                except Exception as exc:
                    failed_two_d_cases[algorithm_mode] = str(exc)
                    reporter.error("2-D solve failed", algorithm_mode=algorithm_mode, error=str(exc))
                    if algorithm_mode == solver_choice.algorithm_mode:
                        raise

        selected_2d = solved_two_d_cases[selected_algorithm_mode]
        full_2d_cinf = solved_two_d_cases.get("cinf", selected_2d)
        full_2d_normal = solved_two_d_cases.get("normal", selected_2d)

        if output_selector.includes("two_d_axial_cinf_csv"):
            write_csv(paths.two_d_axial_cinf_csv, full_2d_rows(full_2d_cinf))
            reporter.artifact(name="two_d_axial_cinf_csv", path=paths.two_d_axial_cinf_csv, category="csv")
        if (output_selector.includes("two_d_axial_normal_csv") or output_selector.includes("two_d_axial_hard_csv")) and "normal" in solved_two_d_cases:
            write_csv(paths.two_d_axial_normal_csv, full_2d_rows(full_2d_normal))
            reporter.artifact(name="two_d_axial_normal_csv", path=paths.two_d_axial_normal_csv, category="csv")
        if output_selector.includes("two_d_diagnostics_csv"):
            write_csv(paths.two_d_diagnostics_csv, diagnostics_rows(selected_2d.numerical_diagnostics or []))
            reporter.artifact(name="two_d_diagnostics_csv", path=paths.two_d_diagnostics_csv, category="csv")

        residual_history = list(
            getattr(
                selected_2d,
                "fully_coupled_residual_history",
                getattr(selected_2d, "fully_coupled_residual_history", []),
            )
        )
        if residual_history:
            if output_selector.includes("two_d_fully_coupled_residual_csv"):
                write_csv(paths.two_d_fully_coupled_residual_csv, fully_coupled_residual_rows(residual_history))
                reporter.artifact(name="two_d_fully_coupled_residual_csv", path=paths.two_d_fully_coupled_residual_csv, category="csv")
            if numerics.two_d.fully_coupled.logging.write_residual_plot and output_selector.includes("two_d_fully_coupled_residual_plot"):
                save_fully_coupled_residual_convergence_plot(
                    residual_history,
                    paths.two_d_fully_coupled_residual_plot,
                )
                reporter.artifact(name="two_d_fully_coupled_residual_plot", path=paths.two_d_fully_coupled_residual_plot, category="plot")

        temperature = np.asarray(selected_2d.temperature_K, dtype=float)
        peak_temperature_index = int(np.argmax(np.max(temperature, axis=1)))
        if output_selector.includes("two_d_validation_axial_centerline_csv"):
            write_csv(paths.two_d_validation_axial_centerline_csv, full_2d_axial_centerline_validation_rows(selected_2d))
            reporter.artifact(name="two_d_validation_axial_centerline_csv", path=paths.two_d_validation_axial_centerline_csv, category="csv")
        if output_selector.includes("two_d_validation_radial_peak_csv"):
            write_csv(paths.two_d_validation_radial_peak_csv, full_2d_radial_validation_rows(selected_2d, peak_temperature_index))
            reporter.artifact(name="two_d_validation_radial_peak_csv", path=paths.two_d_validation_radial_peak_csv, category="csv")
        if output_selector.includes("two_d_validation_radial_outlet_csv"):
            write_csv(paths.two_d_validation_radial_outlet_csv, full_2d_radial_validation_rows(selected_2d, len(selected_2d.z_m) - 1))
            reporter.artifact(name="two_d_validation_radial_outlet_csv", path=paths.two_d_validation_radial_outlet_csv, category="csv")

        summary = summarize_2d_result(selected_2d, trapezoid_integral=trapezoid_integral)
        reporter.metric_group(
            "2-D summary",
            {
                "outlet_temperature_area_mean_K": summary["outlet_temperature_area_mean_K"],
                "outlet_pressure_bar": summary["outlet_pressure_bar"],
                "outlet_CO2_conversion": summary["outlet_CO2_conversion"],
                "axial_mean_temperature_area_mean_K": summary["axial_mean_temperature_area_mean_K"],
                "axial_mean_CO2_conversion": summary["axial_mean_CO2_conversion"],
            },
        )

        if output.write_plots:
            if output_selector.includes("two_d_fields_plot"):
                save_full_2d_methanation_fields(selected_2d, paths.two_d_fields_png)
                reporter.artifact(name="two_d_fields_plot", path=paths.two_d_fields_png, category="plot")
            if (output_selector.includes("two_d_cinf_vs_normal_plot") or output_selector.includes("two_d_cinf_vs_hard_plot")) and "cinf" in solved_two_d_cases and "normal" in solved_two_d_cases:
                save_full_2d_methanation_axial_profiles(full_2d_cinf, full_2d_normal, paths.two_d_cinf_vs_normal_png)
                reporter.artifact(name="two_d_cinf_vs_normal_plot", path=paths.two_d_cinf_vs_normal_png, category="plot")
            if output_selector.includes("two_d_condition_plot"):
                save_condition_number_profiles(selected_2d.numerical_diagnostics or [], paths.two_d_condition_plot)
                reporter.artifact(name="two_d_condition_plot", path=paths.two_d_condition_plot, category="plot")

    return TwoDWorkflowStepResult(
        full_2d_cinf=full_2d_cinf,
        full_2d_normal=full_2d_normal,
        selected_2d=selected_2d,
        summary=summary,
        failed_cases=failed_two_d_cases,
    )


def run_one_d_workflow_step(
    *,
    output,
    steady_1d_numerics,
    params,
    length_m: float,
    diameter_m: float,
    paths,
    output_selector: RequestedOutputSet,
    reporter: WorkflowRunReporter,
    full_2d_cinf,
    full_2d_normal,
    solver_choice,
    trapezoid_integral,
):
    with reporter.section("1-D workflow", method=steady_1d_numerics.method):
        result = run_full_1d_case(
            params,
            length_m,
            diameter_m,
            steady_1d_numerics.method,
            print_progress=steady_1d_numerics.print_progress,
            log_every_n_eval_points=steady_1d_numerics.log_every_n_eval_points,
        )

        if output_selector.includes("one_d_axial_csv"):
            write_csv(paths.one_d_axial_csv, full_1d_rows(result))
            reporter.artifact(name="one_d_axial_csv", path=paths.one_d_axial_csv, category="csv")

        summary = summarize_1d_result(result, trapezoid_integral=trapezoid_integral)
        reporter.metric_group(
            "1-D summary",
            {
                "outlet_temperature_K": summary["outlet_temperature_K"],
                "outlet_pressure_bar": summary["outlet_pressure_bar"],
                "outlet_CO2_conversion": summary["outlet_CO2_conversion"],
                "axial_mean_temperature_K": summary["axial_mean_temperature_K"],
                "axial_mean_CO2_conversion": summary["axial_mean_CO2_conversion"],
            },
        )

        if output.write_plots:
            if output_selector.includes("one_d_summary_plot"):
                save_methanation_1d_summary(result, paths.one_d_summary_png)
                reporter.artifact(name="one_d_summary_plot", path=paths.one_d_summary_png, category="plot")
            if output_selector.includes("one_d_species_plot"):
                save_steady_1d_species_profiles(result, paths.one_d_species_png)
                reporter.artifact(name="one_d_species_plot", path=paths.one_d_species_png, category="plot")
            if full_2d_cinf is not None and output_selector.includes("two_d_vs_one_d_plot"):
                selected_2d = full_2d_cinf if solver_choice.algorithm_mode == "cinf" else full_2d_normal
                save_full_2d_vs_steady_1d_methanation(selected_2d, result, paths.two_d_vs_one_d_png)
                reporter.artifact(name="two_d_vs_one_d_plot", path=paths.two_d_vs_one_d_png, category="plot")

    return OneDWorkflowStepResult(result=result, summary=summary)


def run_taylor_study_step(
    *,
    config,
    solver_choice,
    numerics,
    transport,
    params,
    length_m: float,
    diameter_m: float,
    output_selector: RequestedOutputSet,
    reporter: WorkflowRunReporter,
    run_root: Path,
    build_2d_model_config: Callable[..., Any],
    solver_type_for_algorithm_mode: Callable[[str, str], str],
):
    selected_algorithm_mode = solver_choice.algorithm_mode
    selected_solver_type = solver_type_for_algorithm_mode(solver_choice.solver_type, selected_algorithm_mode)
    taylor_differentiation = config.taylor_study.differentiation
    taylor_expansion = config.taylor_study.expansion

    with reporter.section(
        "Taylor study",
        method=taylor_differentiation.method,
        max_order=taylor_expansion.max_order,
    ):
        mapped_model = TaylorModelEvaluator(
            params=params,
            numerics=numerics,
            transport=transport,
            length_m=length_m,
            diameter_m=diameter_m,
            solver_type=selected_solver_type,
            algorithm_mode=selected_algorithm_mode,
            build_2d_model_config=build_2d_model_config,
        )

        origin = np.asarray(
            [
                length_m,
                diameter_m,
                config.inlet.pressure_bar,
                config.inlet.temperature_K,
                config.cooling.wall_temperature_K,
                config.cooling.wall_heat_transfer_W_per_m2_K,
            ],
            dtype=float,
        )
        tensors = derivative_tensors(
            mapped_model,
            origin,
            taylor_expansion.max_order,
            method=taylor_differentiation.method,
            steps=(
                taylor_differentiation.finite_difference_steps
                if taylor_differentiation.method.strip().lower() == "finite_difference"
                else None
            ),
        )
        validations = validate_taylor_at_points(
            mapped_model,
            tensors,
            origin,
            taylor_expansion.evaluation_points,
            range(0, taylor_expansion.max_order + 1),
        )
        reporter.metric_group(
            "Taylor study configuration",
            {
                "evaluation_points": len(taylor_expansion.evaluation_points),
                "method": taylor_differentiation.method,
                "max_order": taylor_expansion.max_order,
            },
        )

        taylor_path = run_root / "data" / "comparison" / "taylor_signature" / "full2d_taylor_validation.csv"
        if output_selector.includes("taylor_validation_csv"):
            write_csv(
                taylor_path,
                taylor_validation_rows(
                    validations,
                    output_names=("T_out", "P_out", "X_CO2", "S_CH4"),
                    variable_names=taylor_expansion.variable_names,
                ),
            )
            reporter.artifact(name="taylor_validation_csv", path=taylor_path, category="csv")
            return TaylorWorkflowStepResult(csv_path=taylor_path)

    return TaylorWorkflowStepResult(csv_path=None)


__all__ = [
    "OneDWorkflowStepResult",
    "TaylorModelEvaluator",
    "TaylorWorkflowStepResult",
    "TwoDWorkflowStepResult",
    "run_one_d_workflow_step",
    "run_taylor_study_step",
    "run_two_d_workflow_step",
]
