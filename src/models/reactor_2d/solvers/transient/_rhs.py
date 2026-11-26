"""First verified physical-time FVM residual for a pseudo-homogeneous packed bed.

Assumptions of THIS STAGE ONLY:
  - fixed inlet pressure P, fixed and spatially uniform superficial velocity u;
  - constant inlet-based gas cp and density in the energy equation;
  - constant axial/radial effective diffusivity and conductivity;
  - one gas composition/temperature field; no momentum PDE or gas-solid split.

A reactive constant-(P,u) mixture generally violates total gas continuity and
P/(RT) = sum_i C_i. The result reports the EOS mismatch explicitly. This is a
verification prototype, NOT a fully coupled predictive transient gas-flow model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import lil_matrix

from .....chemistry import RGAS, MixtureState
from ._state import unpack_state, pack_state


@dataclass(frozen=True)
class FrozenTransport:
    pressure_Pa: float
    velocity_m_s: float
    gas_rho_cp_J_m3_K: float
    bed_rho_cp_J_m3_K: float
    inlet_concentrations_mol_m3: np.ndarray
    inlet_temperature_K: float


def frozen_transport(model) -> FrozenTransport:
    inlet = model.inputs.inlet
    geom = model.inputs.geometry
    eps = geom.bed_porosity
    if not (0.0 < eps < 1.0):
        raise ValueError("Bed porosity must be strictly between 0 and 1")
    if not (geom.radius_m > 0 and geom.length_m > 0):
        raise ValueError("Reactor diameter and length must be positive")
    if inlet.pressure_Pa <= 0 or inlet.temperature_K <= 0 or inlet.total_molar_flow_mol_per_s <= 0:
        raise ValueError("Frozen flow requires positive inlet pressure, T and molar flow")
    x = inlet.normalized_mole_fractions()
    c_tot = inlet.pressure_Pa / (RGAS * inlet.temperature_K)
    cin = np.array([x.get(name, 0.0) * c_tot for name in model.species_order])
    prop = model.catalog.mixture_properties(
        MixtureState(inlet.pressure_Pa, inlet.temperature_K, x)
    )
    velocity = inlet.total_molar_flow_mol_per_s / (c_tot * geom.cross_section_area_m2)
    heat_gas = prop.density_kg_per_m3 * prop.cp_mass_J_per_kg_K
    heat_bed = eps * heat_gas + (1.0 - eps) * (
        model.inputs.catalyst.catalyst_density_kg_per_m3
        * model.inputs.catalyst.catalyst_cp_J_per_kg_K
    )
    return FrozenTransport(
        pressure_Pa=inlet.pressure_Pa,
        velocity_m_s=float(velocity),
        gas_rho_cp_J_m3_K=float(heat_gas),
        bed_rho_cp_J_m3_K=float(heat_bed),
        inlet_concentrations_mol_m3=cin,
        inlet_temperature_K=float(inlet.temperature_K),
    )


class TransientSpatialRHS:
    """Conservative z/r cell balance; fields are (species,z,r)."""
    def __init__(self, model, *, reaction_enabled=True):
        self.model = model
        grid = model.inputs.grid
        geom = model.inputs.geometry
        if grid.Nz < 2 or grid.Nr < 1:
            raise ValueError("Transient FVM needs Nz >= 2 and Nr >= 1")
        if grid.radial_discretization != "fvm":
            raise ValueError("Stage 2 transient implementation supports radial_discretization='fvm' only")
        tr = grid.transport
        self.nz, self.nr = grid.Nz, grid.Nr
        self.ns = len(model.species_order)
        self.dz = geom.length_m / self.nz
        self.dr = geom.radius_m / self.nr
        self.z = (np.arange(self.nz) + 0.5) * self.dz
        self.r_edges = np.asarray(model.radial_grid.edges, dtype=float).copy()
        self.r = np.asarray(model.radial_grid.cell_centers, dtype=float).copy()
        self.radial_center_distances = np.diff(self.r)
        self.radial_cell_widths = np.diff(self.r_edges)
        self.wall_center_distance = float(self.r_edges[-1] - self.r[-1])
        self.radial_denominator = self.r_edges[1:]**2 - self.r_edges[:-1]**2
        self.eps = geom.bed_porosity
        self.dax = float(tr.axial_species_diffusivity_m2_s)
        self.dr_species = float(tr.radial_species_diffusivity_m2_s)
        self.lax = float(tr.axial_thermal_conductivity_W_m_K)
        self.lr = float(tr.radial_thermal_conductivity_W_m_K)
        self.hwall = float(model.inputs.heat_transfer.wall_heat_transfer_W_per_m2_K)
        self.twall = float(model.inputs.heat_transfer.wall_temperature_K)
        self.reaction_enabled = bool(reaction_enabled)
        self.frozen = frozen_transport(model)
        self.active_inlet_concentrations_mol_m3 = self.frozen.inlet_concentrations_mol_m3.copy()
        if min(self.dax, self.dr_species, self.lax, self.lr, self.hwall) < 0:
            raise ValueError("Transport coefficients and wall heat transfer must be nonnegative")
        self.wall_h_eff = (1.0 / (1.0 / self.hwall + self.wall_center_distance / self.lr)
                           if self.hwall > 0 and self.lr > 0 else 0.0)
        self.wall_av = 2.0 * geom.radius_m / self.radial_denominator[-1]
        self.last_rate_mol_m3_s = np.zeros((self.nz, self.nr))

    def set_inlet_concentrations(self, concentrations: np.ndarray) -> None:
        """Set the inlet composition for an entire integration segment.

        The flow, inlet temperature, and pressure stay frozen as in Stage 2.
        """
        values = np.asarray(concentrations, dtype=float)
        if values.shape != (self.ns,) or not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("Inlet concentrations must have shape (Ns,), finite and nonnegative")
        self.active_inlet_concentrations_mol_m3 = values.copy()

    def initial_fields(self) -> tuple[np.ndarray, np.ndarray]:
        return (np.broadcast_to(self.frozen.inlet_concentrations_mol_m3[:,None,None],
                                (self.ns, self.nz, self.nr)).copy(),
                np.full((self.nz, self.nr), self.frozen.inlet_temperature_K))

    def _axial_divergence(self, field: np.ndarray, inlet_field: np.ndarray,
                          advection: float, conductivity: float) -> np.ndarray:
        """One-way upwind positive flow + diffusion; inlet Dirichlet, outlet zero gradient.

        Conductivity is eps*D [m2/s] for species, lambda [W/m/K] for heat.
        Input field can have arbitrary batch dims, with (Nz,Nr) as last two.
        """
        flux = np.zeros(field.shape[:-2] + (self.nz + 1, self.nr))
        inlet = np.broadcast_to(np.asarray(inlet_field)[..., None, None], field.shape[:-2] + (1, self.nr))
        flux[..., 0, :] = advection * inlet[..., 0, :] + 2.0 * conductivity * (inlet[..., 0, :] - field[..., 0, :]) / self.dz
        flux[..., 1:-1, :] = advection * field[..., :-1, :] + conductivity * (field[..., :-1, :] - field[..., 1:, :]) / self.dz
        flux[..., -1, :] = advection * field[..., -1, :]
        return (flux[..., :-1, :] - flux[..., 1:, :]) / self.dz

    def _radial_divergence(self, field: np.ndarray, conductivity: float) -> np.ndarray:
        term = np.zeros_like(field)
        if conductivity == 0.0:
            return term
        q = conductivity * (field[..., 1:] - field[..., :-1]) / self.radial_center_distances
        face = self.r_edges[1:-1]
        term[..., :-1] += q * 2.0 * face / self.radial_denominator[:-1]
        term[..., 1:] -= q * 2.0 * face / self.radial_denominator[1:]
        return term

    def reaction_sources(self, c: np.ndarray, temp: np.ndarray,
                         pressure_by_z: np.ndarray | None = None) -> tuple[np.ndarray,np.ndarray]:
        if not self.reaction_enabled:
            self.last_rate_mol_m3_s = np.zeros((self.nz,self.nr))
            return np.zeros_like(c), np.zeros_like(temp)
        species = np.zeros_like(c)
        heat = np.zeros_like(temp)
        rates = np.zeros_like(temp)
        # Reuse existing kinetic law (rates per catalyst volume) & heat-release.
        # Never clip state in mass transport. Clip only the kinetic evaluation
        # to avoid an invalid fractional power at tentative negative BDF states.
        kinetic_c = np.maximum(c, 0.0)
        safe_T = np.maximum(temp, 250.0)
        for iz in range(self.nz):
            rate, _, heat_release = self.model.cell_reaction_terms(
                kinetic_c[:, iz, :], safe_T[iz],
                self.frozen.pressure_Pa if pressure_by_z is None else float(pressure_by_z[iz])
            )
            rates[iz] = rate
            heat[iz] = heat_release
        species[:] = (1.0 - self.eps) * self.model.stoichiometric_vector[:,None,None] * rates[None,:,:]
        self.last_rate_mol_m3_s = rates
        return species, heat

    def __call__(self, t: float, y: np.ndarray) -> np.ndarray:
        c, temp = unpack_state(y, self.ns, self.nz, self.nr)
        u = self.frozen.velocity_m_s
        species_rhs = (
            self._axial_divergence(c, self.active_inlet_concentrations_mol_m3,
                                   u, self.eps * self.dax)
            + self._radial_divergence(c, self.eps * self.dr_species)
        )
        energy_rhs = (
            self._axial_divergence(temp, np.asarray(self.frozen.inlet_temperature_K),
                                   self.frozen.gas_rho_cp_J_m3_K * u, self.lax)
            + self._radial_divergence(temp, self.lr)
        )
        # Robin wall: wall area / outer-ring volume, W/m3.
        energy_rhs[:, -1] += (self.wall_h_eff * self.wall_av
                                  * (self.twall - temp[:, -1]))
        sources, heat = self.reaction_sources(c, temp)
        species_rhs += sources
        energy_rhs += heat
        return pack_state(species_rhs / self.eps,
                          energy_rhs / self.frozen.bed_rho_cp_J_m3_K)

    def jac_sparsity(self):
        """Sparsity for local chemistry/energy coupling + same-species FVM neighbours."""
        block = self.nz * self.nr
        size = (self.ns + 1) * block
        s = lil_matrix((size, size), dtype=np.int8)
        for j in range(self.nz):
            for k in range(self.nr):
                cell = j*self.nr + k
                local = [a*block + cell for a in range(self.ns+1)]
                s[np.ix_(local,local)] = 1
                neighbour = [((j-1)*self.nr+k) if j>0 else None,
                             ((j+1)*self.nr+k) if j<self.nz-1 else None,
                             (j*self.nr+k-1) if k>0 else None,
                             (j*self.nr+k+1) if k<self.nr-1 else None]
                for a in range(self.ns+1):
                    for n in neighbour:
                        if n is not None:
                            s[a*block+cell,a*block+n]=1
        return s.tocsr()


__all__ = ["TransientSpatialRHS", "FrozenTransport", "frozen_transport"]
