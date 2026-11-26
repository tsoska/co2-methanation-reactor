from __future__ import annotations

from dataclasses import replace

from ..models.reactor_1d.steady_methanation import Steady1DMethanationModel


def run_full_1d_case(
    params,
    length_m: float,
    diameter_m: float,
    method: str,
    print_progress: bool = True,
    log_every_n_eval_points: int = 25,
):
    model = Steady1DMethanationModel.from_reactor_params(params, length_m=length_m, diameter_m=diameter_m)
    model = Steady1DMethanationModel(
        replace(
            model.inputs,
            solver=replace(
                model.inputs.solver,
                method=method,
                print_progress=print_progress,
                log_every_n_eval_points=log_every_n_eval_points,
            ),
        )
    )
    return model.solve()


__all__ = ["run_full_1d_case"]
