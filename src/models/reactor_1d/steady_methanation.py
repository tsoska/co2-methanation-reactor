from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
from scipy.integrate import solve_ivp

from ...physics.transport import CatalystGeometry, HeatTransferConfig, PackedBedGeometry, PackedBedTransport
from ...chemistry import (
    MixtureState,
    MethanationKinetics,
    MethanationKineticsConfig,
    SpeciesCatalog,
    mole_fractions_from_flows,
    RGAS,
)


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Steady1DInlet:
    pressure_Pa: float = 20.0e5
    temperature_K: float = 550.0
    total_molar_flow_mol_per_s: float = 2.0
    mole_fractions: Dict[str, float] | None = None

    def normalized_mole_fractions(self) -> Dict[str, float]:
        if self.mole_fractions is None:
            return {"CO2": 0.25, "H2": 0.70, "CH4": 0.0, "H2O": 0.0, "N2": 0.05}
        total = sum(max(v, 0.0) for v in self.mole_fractions.values())
        if total <= 0.0:
            raise ValueError("Inlet mole fractions must sum to a positive value")
        return {name: max(value, 0.0) / total for name, value in self.mole_fractions.items()}


@dataclass(frozen=True)
class Steady1DSolverConfig:
    method: str = "BDF"
    rtol: float = 1e-7
    atol: float = 1e-10
    max_step_m: float = 0.02
    n_eval_points: int = 250
    print_progress: bool = True
    log_every_n_eval_points: int = 25
    pressure_floor_Pa: float = 1e4
    temperature_floor_K: float = 250.0
    molar_flow_floor_mol_per_s: float = 1e-14


@dataclass(frozen=True)
class Steady1DInputs:
    inlet: Steady1DInlet
    geometry: PackedBedGeometry
    catalyst: CatalystGeometry
    heat_transfer: HeatTransferConfig
    kinetics: MethanationKineticsConfig
    solver: Steady1DSolverConfig = Steady1DSolverConfig()


@dataclass(frozen=True)
class Steady1DResult:
    z_m: np.ndarray
    temperature_K: np.ndarray
    pressure_bar: np.ndarray
    molar_flows_mol_per_s: Dict[str, np.ndarray]
    mole_fractions: Dict[str, np.ndarray]
    conversion_CO2: np.ndarray
    methane_selectivity: np.ndarray
    reaction_rate_mol_per_m3_s: np.ndarray
    heat_release_W_per_m: np.ndarray
    solver_success: bool
    solver_message: str


class Steady1DMethanationModel:
    species_order: Sequence[str] = ("CO2", "H2", "CH4", "H2O", "N2")
    stoichiometric_vector = np.asarray([-1.0, -4.0, 1.0, 2.0, 0.0], dtype=float)

    def __init__(self, inputs: Steady1DInputs, catalog: SpeciesCatalog | None = None):
        self.inputs = inputs
        self.catalog = catalog or SpeciesCatalog.methanation()
        self.kinetics = MethanationKinetics(self.catalog, inputs.kinetics)

    @classmethod
    def from_reactor_params(cls, reactor_params, length_m: float, diameter_m: float) -> "Steady1DMethanationModel":
        inlet_mole_fractions = reactor_params.inlet_mole_fractions() if hasattr(reactor_params, "inlet_mole_fractions") else {
            "CO2": reactor_params.yA0,
            "H2": 0.70,
            "CH4": 0.0,
            "H2O": 0.0,
            "N2": max(0.0, 0.30 - reactor_params.yA0),
        }
        inlet = Steady1DInlet(
            pressure_Pa=reactor_params.P0,
            temperature_K=reactor_params.T0,
            total_molar_flow_mol_per_s=reactor_params.Ftot0,
            mole_fractions=inlet_mole_fractions,
        )
        geometry = PackedBedGeometry(
            length_m=length_m,
            diameter_m=diameter_m,
            particle_diameter_m=reactor_params.dp,
            bed_porosity=reactor_params.eps_bed,
        )
        catalyst = CatalystGeometry(catalyst_density_kg_per_m3=getattr(reactor_params, "catalyst_density_kg_per_m3", 1244.0))
        heat_transfer = HeatTransferConfig(
            wall_temperature_K=reactor_params.T_cool,
            wall_heat_transfer_W_per_m2_K=reactor_params.h_wall,
        )
        kinetics = MethanationKineticsConfig(
            k0_mol_per_m3_s_atm_order=getattr(reactor_params, "k0_mol_per_m3_s_atm_order", 18.0e3),
            activation_energy_J_per_mol=getattr(reactor_params, "activation_energy_J_per_mol", 70_000.0),
            reaction_order=getattr(reactor_params, "reaction_order", 0.15),
            catalyst_density_kg_per_m3=catalyst.catalyst_density_kg_per_m3,
            effectiveness_factor=1.0,
            reversible=bool(getattr(reactor_params, "reversible", True)),
            model_name=getattr(reactor_params, "kinetics_model_name", "project_default"),
            zhang_apply_author_scaling=bool(getattr(reactor_params, "zhang_apply_author_scaling", True)),
            zhang_temperature_override_K=getattr(reactor_params, "zhang_temperature_override_K", None),
        )
        return cls(Steady1DInputs(inlet, geometry, catalyst, heat_transfer, kinetics))

    def initial_state(self) -> np.ndarray:
        x0 = self.inputs.inlet.normalized_mole_fractions()
        flows = [self.inputs.inlet.total_molar_flow_mol_per_s * x0.get(name, 0.0) for name in self.species_order]
        return np.asarray([self.inputs.inlet.temperature_K, self.inputs.inlet.pressure_Pa, *flows], dtype=float)

    def split_state(self, y: np.ndarray) -> tuple[float, float, np.ndarray, Dict[str, float]]:
        T = max(float(y[0]), self.inputs.solver.temperature_floor_K)
        P = max(float(y[1]), self.inputs.solver.pressure_floor_Pa)
        flows = np.maximum(np.asarray(y[2:], dtype=float), self.inputs.solver.molar_flow_floor_mol_per_s)
        mole_fractions = mole_fractions_from_flows(self.species_order, flows)
        return T, P, flows, mole_fractions

    def rhs(self, z: float, y: np.ndarray) -> np.ndarray:
        T, P, flows, x = self.split_state(y)
        total_flow = max(float(np.sum(flows)), self.inputs.solver.molar_flow_floor_mol_per_s)
        state = MixtureState(pressure_Pa=P, temperature_K=T, mole_fractions=x)
        properties = self.catalog.mixture_properties(state)
        volumetric_flow = total_flow * RGAS * T / P
        velocity = volumetric_flow / self.inputs.geometry.cross_section_area_m2
        rate = self.kinetics.rate(state)
        effective_reaction_volume_per_length = self.inputs.geometry.cross_section_area_m2 * (1.0 - self.inputs.geometry.bed_porosity)
        source_per_length = rate.net_rate_mol_per_m3_s * effective_reaction_volume_per_length
        dflows_dz = self.stoichiometric_vector * source_per_length

        h_bed = PackedBedTransport.lumped_bed_to_wall_heat_transfer(
            self.inputs.geometry,
            self.inputs.catalyst,
            properties,
            velocity,
            area_factor=self.inputs.heat_transfer.area_factor,
        )
        wall_heat_W_per_m = PackedBedTransport.overall_wall_heat_flux_per_length(
            T,
            self.inputs.geometry,
            self.inputs.heat_transfer,
            effective_h_W_per_m2_K=0.5 * (h_bed + self.inputs.heat_transfer.wall_heat_transfer_W_per_m2_K),
        )
        reaction_heat_W_per_m = -rate.reaction_enthalpy_J_per_mol * source_per_length
        heat_capacity_flow = max(total_flow * properties.cp_molar_J_per_mol_K, 1e-12)
        dT_dz = (reaction_heat_W_per_m + wall_heat_W_per_m) / heat_capacity_flow
        dP_dz = PackedBedTransport.ergun_dPdz(self.inputs.geometry, properties, velocity)
        return np.asarray([dT_dz, dP_dz, *dflows_dz], dtype=float)

    def solve(self) -> Steady1DResult:
        z_eval = np.linspace(0.0, self.inputs.geometry.length_m, self.inputs.solver.n_eval_points)
        log_every = max(int(self.inputs.solver.log_every_n_eval_points), 1)
        log_indices = list(range(0, len(z_eval), log_every))
        if log_indices[-1] != len(z_eval) - 1:
            log_indices.append(len(z_eval) - 1)
        next_log_pointer = 0
        rhs_evaluations = 0
        inlet_total_flow = float(self.inputs.inlet.total_molar_flow_mol_per_s)
        inlet_co2_fraction = float(self.inputs.inlet.normalized_mole_fractions().get("CO2", 0.0))
        inlet_co2_flow = max(inlet_total_flow * inlet_co2_fraction, 1.0e-30)

        def logging_rhs(z: float, y: np.ndarray) -> np.ndarray:
            nonlocal next_log_pointer, rhs_evaluations
            rhs_evaluations += 1
            if self.inputs.solver.print_progress:
                T, P, flows, x = self.split_state(y)
                while next_log_pointer < len(log_indices) and z >= z_eval[log_indices[next_log_pointer]] - 1.0e-12:
                    co2_flow = max(float(flows[0]), 0.0)
                    conversion = (inlet_co2_flow - co2_flow) / inlet_co2_flow
                    LOGGER.info(
                        "1D progress: z=%.4f/%.4f m (%.1f%%), T=%.2f K, P=%.3f bar, X_CO2~=%.5f, rhs_evals=%d",
                        z,
                        self.inputs.geometry.length_m,
                        100.0 * z / max(self.inputs.geometry.length_m, 1.0e-30),
                        T,
                        P / 1e5,
                        conversion,
                        rhs_evaluations,
                    )
                    next_log_pointer += 1
            return self.rhs(z, y)

        sol = solve_ivp(
            logging_rhs,
            (0.0, self.inputs.geometry.length_m),
            self.initial_state(),
            method=self.inputs.solver.method,
            t_eval=z_eval,
            rtol=self.inputs.solver.rtol,
            atol=self.inputs.solver.atol,
            max_step=self.inputs.solver.max_step_m,
        )
        if self.inputs.solver.print_progress and next_log_pointer < len(log_indices):
            T, P, flows, _x = self.split_state(sol.y[:, -1])
            co2_flow = max(float(flows[0]), 0.0)
            conversion = (inlet_co2_flow - co2_flow) / inlet_co2_flow
            LOGGER.info(
                "1D progress: z=%.4f/%.4f m (100.0%%), T=%.2f K, P=%.3f bar, X_CO2~=%.5f, rhs_evals=%d",
                self.inputs.geometry.length_m,
                self.inputs.geometry.length_m,
                T,
                P / 1e5,
                conversion,
                rhs_evaluations,
            )
        return self.postprocess(sol)

    def postprocess(self, sol) -> Steady1DResult:
        z = sol.t
        y = sol.y
        temperature = y[0]
        pressure_bar = y[1] / 1e5
        flows = {name: np.maximum(y[2 + idx], 0.0) for idx, name in enumerate(self.species_order)}
        mole_fractions = {}
        conversion = np.zeros_like(z)
        methane_selectivity = np.zeros_like(z)
        reaction_rates = np.zeros_like(z)
        heat_release = np.zeros_like(z)
        initial_CO2 = max(flows["CO2"][0], 1e-30)
        for idx in range(len(z)):
            flow_vector = np.asarray([flows[name][idx] for name in self.species_order], dtype=float)
            x = mole_fractions_from_flows(self.species_order, flow_vector)
            for name in self.species_order:
                mole_fractions.setdefault(name, np.zeros_like(z))[idx] = x[name]
            conversion[idx] = (initial_CO2 - flows["CO2"][idx]) / initial_CO2
            methane_selectivity[idx] = flows["CH4"][idx] / max(initial_CO2 - flows["CO2"][idx], 1e-30)
            state = MixtureState(pressure_Pa=max(y[1, idx], self.inputs.solver.pressure_floor_Pa), temperature_K=max(temperature[idx], self.inputs.solver.temperature_floor_K), mole_fractions=x)
            rate = self.kinetics.rate(state)
            source_per_length = rate.net_rate_mol_per_m3_s * self.inputs.geometry.cross_section_area_m2 * (1.0 - self.inputs.geometry.bed_porosity)
            reaction_rates[idx] = rate.net_rate_mol_per_m3_s
            heat_release[idx] = -rate.reaction_enthalpy_J_per_mol * source_per_length
        return Steady1DResult(
            z_m=z,
            temperature_K=temperature,
            pressure_bar=pressure_bar,
            molar_flows_mol_per_s=flows,
            mole_fractions=mole_fractions,
            conversion_CO2=conversion,
            methane_selectivity=methane_selectivity,
            reaction_rate_mol_per_m3_s=reaction_rates,
            heat_release_W_per_m=heat_release,
            solver_success=bool(sol.success),
            solver_message=str(sol.message),
        )
