from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...chemistry.mixture_properties import MixtureProperties


@dataclass(frozen=True)
class PackedBedGeometry:
    length_m: float = 2.0
    diameter_m: float = 0.08
    particle_diameter_m: float = 2.0e-3
    bed_porosity: float = 0.42

    @property
    def radius_m(self) -> float:
        return self.diameter_m / 2.0

    @property
    def cross_section_area_m2(self) -> float:
        return 0.25 * np.pi * self.diameter_m**2

    @property
    def wall_area_per_length_m(self) -> float:
        return np.pi * self.diameter_m

    @property
    def volume_m3(self) -> float:
        return self.cross_section_area_m2 * self.length_m


@dataclass(frozen=True)
class CatalystGeometry:
    pellet_diameter_m: float = 3.2e-3
    pore_diameter_m: float = 8.6e-9
    pellet_porosity: float = 0.5
    tortuosity: float = 3.0
    catalyst_density_kg_per_m3: float = 1244.0
    catalyst_cp_J_per_kg_K: float = 1107.0
    catalyst_conductivity_W_per_m_K: float = 0.4


@dataclass(frozen=True)
class HeatTransferConfig:
    wall_temperature_K: float = 500.0
    wall_heat_transfer_W_per_m2_K: float = 150.0
    area_factor: float = 1.0


class PackedBedTransport:
    @staticmethod
    def ergun_dPdz(
        geometry: PackedBedGeometry,
        properties: MixtureProperties,
        superficial_velocity_m_per_s: float,
    ) -> float:
        eps = geometry.bed_porosity
        dp = geometry.particle_diameter_m
        mu = properties.viscosity_Pa_s
        rho = properties.density_kg_per_m3
        # Ergun (1952), Chemical Engineering Progress 48(2), 89–94.
        term1 = 150.0 * (1.0 - eps) ** 2 * mu * superficial_velocity_m_per_s / (dp**2 * eps**3)
        term2 = 1.75 * (1.0 - eps) * rho * superficial_velocity_m_per_s**2 / (dp * eps**3)
        return -(term1 + term2)

    @staticmethod
    def particle_reynolds(properties: MixtureProperties, geometry: PackedBedGeometry, superficial_velocity_m_per_s: float) -> float:
        return properties.density_kg_per_m3 * superficial_velocity_m_per_s * geometry.particle_diameter_m / max(properties.viscosity_Pa_s, 1e-30)

    @staticmethod
    def prandtl(properties: MixtureProperties) -> float:
        return properties.cp_mass_J_per_kg_K * properties.viscosity_Pa_s / max(properties.conductivity_W_per_m_K, 1e-30)

    @staticmethod
    def wall_to_bed_heat_transfer(
        geometry: PackedBedGeometry,
        catalyst: CatalystGeometry,
        properties: MixtureProperties,
        superficial_velocity_m_per_s: float,
        area_factor: float = 1.0,
    ) -> float:
        reynolds = max(PackedBedTransport.particle_reynolds(properties, geometry, superficial_velocity_m_per_s), 1e-12)
        prandtl = max(PackedBedTransport.prandtl(properties), 1e-12)
        diameter_ratio = max(geometry.diameter_m / geometry.particle_diameter_m, 1.0)
        base_nusselt = (1.3 + 5.0 / diameter_ratio) + 0.19 * reynolds**0.75 * prandtl**0.33
        return area_factor * base_nusselt * properties.conductivity_W_per_m_K / geometry.particle_diameter_m

    @staticmethod
    def effective_radial_thermal_conductivity(
        geometry: PackedBedGeometry,
        catalyst: CatalystGeometry,
        properties: MixtureProperties,
        superficial_velocity_m_per_s: float,
    ) -> float:
        eps = geometry.bed_porosity
        lambda_g = max(properties.conductivity_W_per_m_K, 1e-30)
        lambda_p = max(catalyst.catalyst_conductivity_W_per_m_K, 1e-30)
        particle_diameter = geometry.particle_diameter_m

        deformation = 1.25 * ((1.0 - eps) / max(eps, 1e-30)) ** (10.0 / 9.0)
        conductivity_ratio = lambda_p / lambda_g
        n_factor = max(1.0 - deformation / max(conductivity_ratio, 1e-30), 1e-12)
        contact_conductivity = (
            2.0
            / n_factor
            * (
                deformation
                / n_factor**2.0
                * (conductivity_ratio - 1.0)
                / max(conductivity_ratio, 1e-30)
                * np.log(max(conductivity_ratio / max(deformation, 1e-30), 1e-30))
                - (deformation + 1.0) / 2.0
                - (deformation - 1.0) / n_factor
            )
        )
        static_bed_conductivity = (
            1.0
            - np.sqrt(max(1.0 - eps, 0.0))
            + np.sqrt(max(1.0 - eps, 0.0)) * contact_conductivity
        ) * lambda_g
        peclet = (
            superficial_velocity_m_per_s
            * properties.density_kg_per_m3
            * properties.cp_mass_J_per_kg_K
            * particle_diameter
            / lambda_g
        )
        return float(max(static_bed_conductivity + peclet * lambda_g / 8.0, lambda_g))

    @staticmethod
    def lumped_bed_to_wall_heat_transfer(
        geometry: PackedBedGeometry,
        catalyst: CatalystGeometry,
        properties: MixtureProperties,
        superficial_velocity_m_per_s: float,
        area_factor: float = 1.0,
    ) -> float:
        gas_wall_h = PackedBedTransport.wall_to_bed_heat_transfer(
            geometry,
            catalyst,
            properties,
            superficial_velocity_m_per_s,
            area_factor=area_factor,
        )
        radial_conductivity = PackedBedTransport.effective_radial_thermal_conductivity(
            geometry,
            catalyst,
            properties,
            superficial_velocity_m_per_s,
        )
        biot_radius = gas_wall_h * geometry.diameter_m / (2.0 * radial_conductivity)
        radial_shape_factor = (biot_radius + 3.0) / (6.0 * (biot_radius + 4.0))
        radial_resistance = geometry.diameter_m * radial_shape_factor / radial_conductivity
        return float(1.0 / (1.0 / max(gas_wall_h, 1e-30) + radial_resistance))

    @staticmethod
    def overall_wall_heat_flux_per_length(
        temperature_K: float,
        geometry: PackedBedGeometry,
        heat_transfer: HeatTransferConfig,
        effective_h_W_per_m2_K: float | None = None,
    ) -> float:
        h = heat_transfer.wall_heat_transfer_W_per_m2_K if effective_h_W_per_m2_K is None else effective_h_W_per_m2_K
        return h * geometry.wall_area_per_length_m * (heat_transfer.wall_temperature_K - temperature_K)
