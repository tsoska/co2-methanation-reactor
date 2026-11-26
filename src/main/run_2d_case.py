from __future__ import annotations

from ..models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel


def run_full_2d_case(
    params,
    length_m: float,
    diameter_m: float,
    config_2d: FullChemistry2DConfig | None = None,
    *legacy_grid_args,
    **grid_overrides,
):
    if config_2d is not None and not isinstance(config_2d, FullChemistry2DConfig):
        legacy_values = (config_2d, *legacy_grid_args)
        if len(legacy_values) < 3:
            raise TypeError("Legacy 2D calls require Nz, Nr, and algorithm_mode")
        config_2d = None
        grid_overrides = {
            "Nz": legacy_values[0],
            "Nr": legacy_values[1],
            "algorithm_mode": legacy_values[2],
            **({"radial_discretization": legacy_values[3]} if len(legacy_values) > 3 else {}),
            **grid_overrides,
        }

    if config_2d is not None and grid_overrides:
        raise TypeError("Pass either `config_2d` or flat grid overrides, not both")

    if config_2d is None:
        config_2d = FullChemistry2DConfig.from_flat(**grid_overrides)

    return FullChemistry2DReactorModel.from_reactor_params(
        params,
        length_m,
        diameter_m,
        config_2d=config_2d,
    ).solve()


__all__ = ["run_full_2d_case"]
