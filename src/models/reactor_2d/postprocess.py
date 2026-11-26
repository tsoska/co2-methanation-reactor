from __future__ import annotations

import numpy as np

from ...chemistry import RGAS
from ...numerics.postprocessing import area_average


def build_full_chemistry_2d_result(
    model,
    result_type,
    z_m: np.ndarray,
    concentration_history: list[np.ndarray],
    temperature_history: list[np.ndarray],
    pressure_history: list[float],
    total_flow_history: list[float],
    rate_history: list[np.ndarray],
    heat_history: list[np.ndarray],
):
    grid = model.inputs.grid
    concentration_array = np.stack(concentration_history, axis=1)
    temperature_array = np.stack(temperature_history, axis=0)
    pressure_array = np.asarray(pressure_history, dtype=float)
    total_flow_array = np.asarray(total_flow_history, dtype=float)
    rate_array = np.stack(rate_history, axis=0)
    heat_array = np.stack(heat_history, axis=0)

    concentrations_by_species = {
        name: concentration_array[index]
        for index, name in enumerate(model.species_order)
    }
    total_concentration_array = model.floor_concentration(np.sum(concentration_array, axis=0))
    mole_fraction = {
        name: model.safe_divide(concentrations_by_species[name], total_concentration_array)
        for name in model.species_order
    }
    mean_concentration = {
        name: area_average(concentrations_by_species[name], model.weights)
        for name in model.species_order
    }
    mean_total_concentration = model.floor_concentration(
        sum(mean_concentration[name] for name in model.species_order)
    )
    mean_mole_fraction = {
        name: model.safe_divide(mean_concentration[name], mean_total_concentration)
        for name in model.species_order
    }
    mean_temperature = area_average(temperature_array, model.weights)

    x_ch4_local = mole_fraction["CH4"]
    local_conversion = model.safe_divide(5.0 * x_ch4_local, 1.0 + 2.0 * x_ch4_local)

    conversion = area_average(local_conversion, model.weights)
    inlet_CO2_flow = (
        model.inputs.inlet.total_molar_flow_mol_per_s
        * model.inputs.inlet.normalized_mole_fractions().get("CO2", 0.0)
    )
    CO2_flow = total_flow_array * mean_mole_fraction["CO2"]
    CH4_flow = total_flow_array * mean_mole_fraction["CH4"]
    converted_CO2_flow = inlet_CO2_flow - CO2_flow
    selectivity_floor = float(model.floor_value(inlet_CO2_flow, 1e-30)) * 1e-12
    selectivity = model.smooth_select(
        converted_CO2_flow - selectivity_floor,
        model.safe_divide(CH4_flow, converted_CO2_flow, floor=selectivity_floor),
        np.zeros_like(CH4_flow),
        steepness=min(1.0 / max(selectivity_floor, 1e-30), 1.0e6),
    )

    return result_type(
        z_m=z_m,
        r_m=model.radial_grid.edges,
        temperature_K=temperature_array,
        pressure_bar=pressure_array / 1.0e5,
        concentration_mol_m3=concentrations_by_species,
        mole_fraction=mole_fraction,
        local_conversion_CO2=local_conversion,
        area_mean_temperature_K=mean_temperature,
        area_mean_mole_fraction=mean_mole_fraction,
        area_mean_concentration_mol_m3=mean_concentration,
        conversion_CO2=conversion,
        methane_selectivity=selectivity,
        reaction_rate_mol_m3_s=rate_array,
        heat_release_W_m3=heat_array,
        total_molar_flow_mol_s=total_flow_array,
        algorithm_mode=grid.algorithm_mode,
    )
