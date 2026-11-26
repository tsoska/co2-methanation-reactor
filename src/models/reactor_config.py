from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MethanationReactorParams:
    P0: float = 20.0e5
    T0: float = 550.0
    Ftot0: float = 2.0
    yCO2_0: float = 0.20
    yH2_0: float = 0.78
    yCH4_0: float = 0.0
    yH2O_0: float = 0.0
    yN2_0: float = 0.02
    eps_bed: float = 0.42
    dp: float = 2.0e-3
    h_wall: float = 350.0
    T_cool: float = 500.0
    catalyst_density_kg_per_m3: float = 1244.0
    k0_mol_per_m3_s_atm_order: float = 18.0e3
    activation_energy_J_per_mol: float = 70_000.0
    reaction_order: float = 0.15
    reversible: bool = True
    kinetics_model_name: str = "project_default"
    zhang_apply_author_scaling: bool = True
    zhang_temperature_override_K: float | None = None

    @classmethod
    def from_workflow_blocks(cls, inlet, geometry, cooling, kinetics) -> "MethanationReactorParams":
        """Assemble the legacy flat parameter object from categorized workflow blocks."""
        feed = dict(inlet.mole_fractions)
        return cls(
            P0=inlet.pressure_Pa,
            T0=inlet.temperature_K,
            Ftot0=inlet.total_molar_flow_mol_per_s,
            yCO2_0=float(feed.get("CO2", 0.0)),
            yH2_0=float(feed.get("H2", 0.0)),
            yCH4_0=float(feed.get("CH4", 0.0)),
            yH2O_0=float(feed.get("H2O", 0.0)),
            yN2_0=float(feed.get("N2", 0.0)),
            eps_bed=geometry.bed_porosity,
            dp=geometry.particle_diameter_m,
            h_wall=cooling.wall_heat_transfer_W_per_m2_K,
            T_cool=cooling.wall_temperature_K,
            catalyst_density_kg_per_m3=kinetics.catalyst_density_kg_per_m3,
            k0_mol_per_m3_s_atm_order=kinetics.pre_exponential_mol_per_m3_s_atm_order,
            activation_energy_J_per_mol=kinetics.activation_energy_J_per_mol,
            reaction_order=kinetics.reaction_order,
            reversible=kinetics.reversible,
            kinetics_model_name=kinetics.model_name,
            zhang_apply_author_scaling=kinetics.zhang_apply_author_scaling,
            zhang_temperature_override_K=kinetics.zhang_temperature_override_K,
        )

    @property
    def yA0(self) -> float:
        return self.yCO2_0

    def inlet_mole_fractions(self) -> dict[str, float]:
        fractions = {
            "CO2": self.yCO2_0,
            "H2": self.yH2_0,
            "CH4": self.yCH4_0,
            "H2O": self.yH2O_0,
            "N2": self.yN2_0,
        }
        total = sum(max(value, 0.0) for value in fractions.values())
        if total <= 0.0:
            raise ValueError("Inlet mole fractions must sum to a positive value")
        return {name: max(value, 0.0) / total for name, value in fractions.items()}

    def to_dict(self) -> dict[str, float]:
        return asdict(self)
