"""Shared 1D and 2D balance operator with integral-Thiele reaction sources."""

import numpy as np

from src.models.reactor_2d.solvers.transient._enthalpy_rhs import EnthalpyErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._pellet_integral import IntegralThiele
from src.physics.transport.axial_transport import edwards_richardson


class IntegralThieleRHS(EnthalpyErgunEOSSpatialRHS):
    axial_dispersion_model = 'scaled'

    def _axial_dispersion_flux(self, c, vel):
        if self.axial_dispersion_model == 'scaled':
            return super()._axial_dispersion_flux(c, vel)
        total = c.sum(axis=0)
        # Empty cells carry no defined composition. The reactor normally has positive pressure.
        fractions = np.divide(c, total, out=np.zeros_like(c), where=total.real > 0)
        occupied = (total[:-1].real > 0) & (total[1:].real > 0)
        face_total = np.where(occupied, 0.5 * (total[:-1] + total[1:]), 0.0)
        fraction_drop = fractions[:, :-1] - fractions[:, 1:]
        return self.eps * self._axial_dispersion_faces(vel) * face_total * fraction_drop / self.dz

    def _axial_dispersion_faces(self, vel):
        if self.axial_dispersion_model == 'scaled':
            return super()._axial_dispersion_faces(vel)
        molecular = self.flow.transport.reference[2] * self.flow.d_ratio
        molecular_face = 0.5 * (molecular[:-1] + molecular[1:])
        velocity_face = vel[1:-1].reshape(self.nz - 1, -1)
        return edwards_richardson(molecular_face, velocity_face, self.d_particle, self.eps)

    def __init__(self, model, rate_function=None, initial_mole_fractions=None):
        settings = model.inputs.grid.transient_mol
        super().__init__(model, outlet_pressure_Pa=settings.outlet_pressure_Pa)
        self.pellet = IntegralThiele(model, settings.pellet_effective_diffusivity_m2_s,
                                     rate_function=rate_function)
        self.initial_mole_fractions = initial_mole_fractions

    def initial_fields(self):
        c,t=super().initial_fields()
        if self.initial_mole_fractions is not None:
            x=np.array([self.initial_mole_fractions[k] for k in self.model.species_order])
            if np.array_equal(x,self.flow.xin): return c,t
            # Preserve the same total concentration and hence P(z),T(z).
            c=x[:,None,None]*c.sum(axis=0)[None,:,:]
        return c,t

    def reaction_sources(self,c,temp,pressure_by_z=None):
        if not self.reaction_enabled:
            return np.zeros_like(c),np.zeros_like(temp)
        rates,self.last_eta,self.last_phi,self.last_intrinsic = self.pellet.evaluate(c,temp)
        self.last_rate_mol_m3_s=rates
        sources=(1-self.eps)*self.model.stoichiometric_vector[:,None,None]*rates[None,:,:]
        # Formation energies are already included in the conservative U balance.
        return sources,np.zeros_like(temp)
