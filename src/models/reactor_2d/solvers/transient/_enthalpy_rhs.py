"""variable-cp energy balance using species enthalpy fluxes.

Conservative internal-energy equation for a pseudo-homogeneous packed bed:
    d[eps sum(C_i u_i(T)) + S_s (T-Tref)]/dt
      = - div( sum_i h_i(T) N_i + q_conduction) + q_wall,
where u_i = h_i - R*T [J/mol] and S_s=(1-eps)*rho_s*cp_s [J/m3/K].
N_i is the exact FV molar flux already used by each species balance;
formation enthalpies are included in NASA h_i. There is intentionally NO
separate (-Delta H)*rate term, preventing double counting of reaction heat.

This internal-energy formulation accounts for flow work through h_i*N_i
and variable ideal-gas cv through h_i-R*T. It does not solve the full
compressible Navier-Stokes momentum/kinetic-energy equations. Effective
conduction and dispersion coefficients are still constant. Solid cp is
constant. Pressure and superficial velocity retain the approximate
radial-average EOS + quasi-steady Ergun closure of Stage 4.
"""
from __future__ import annotations

import numpy as np

from .....chemistry import RGAS
from ._ergun_rhs import ErgunEOSSpatialRHS
from ._state import pack_state, unpack_state


class EnthalpyErgunEOSSpatialRHS(ErgunEOSSpatialRHS):
    """Spatial residual for the EOS/Ergun flow model with consistent enthalpy transport."""

    def __init__(self, model, *, reaction_enabled=True, outlet_pressure_Pa=None):
        super().__init__(model, reaction_enabled=reaction_enabled,
                         outlet_pressure_Pa=outlet_pressure_Pa)
        self._species = [model.catalog.species[n] for n in model.species_order]
        cat = model.inputs.catalyst
        self.k_pellet = cat.catalyst_conductivity_W_per_m_K
        self.d_particle = model.inputs.geometry.particle_diameter_m
        self.d_tube = 2.0 * self.r_edges[-1]
        self.solid_rho_cp = (1.0-self.eps)*cat.catalyst_density_kg_per_m3*cat.catalyst_cp_J_per_kg_K
        if self.solid_rho_cp <= 0:
            raise ValueError('Catalyst solid volumetric heat capacity must be positive')
        self.last_energy_terms = None

    def set_solid_cp_table(self, table):
        temperatures, cp = np.array(table).T
        volumetric = cp * (1-self.eps) * self.model.inputs.catalyst.catalyst_density_kg_per_m3
        # Constant extrapolation at both endpoints, linear interpolation within.
        slope = np.r_[np.diff(volumetric)/np.diff(temperatures), 0.]
        energy = np.r_[temperatures[0]*volumetric[0],
                       temperatures[0]*volumetric[0] + np.cumsum(
                           .5*(volumetric[:-1]+volumetric[1:])*np.diff(temperatures))]
        self.solid_table = temperatures, volumetric, slope, energy

    def solid_storage(self, t, integrated=False):
        if not hasattr(self, 'solid_table'):
            return self.solid_rho_cp*t if integrated else self.solid_rho_cp
        temp, cp, slope, energy = self.solid_table
        idx = np.clip(np.searchsorted(temp, t.real, side='right')-1, 0, len(temp)-1)
        dt = t-temp[idx]
        local_slope = np.where(t.real < temp[0], 0., slope[idx])
        if integrated:
            return energy[idx] + dt*(cp[idx] + .5*local_slope*dt)
        return cp[idx] + local_slope*dt

    def thermo(self, temperature: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        """Return NASA enthalpy h_i [J/mol] and cp_i [J/mol/K], shape (Ns, *T.shape)."""
        temp = np.asarray(temperature,dtype=float)
        vals = np.maximum(temp,250.0).reshape(-1)
        h = np.empty((self.ns, vals.size))
        cp = np.empty_like(h)
        for i, sp in enumerate(self._species):
            h[i] = RGAS*vals*sp.nasa.h_RT(vals)
            cp[i] = RGAS*sp.nasa.cp_R(vals)
        return h.reshape((self.ns,)+temp.shape), cp.reshape((self.ns,)+temp.shape)

    def _axial_dispersion_faces(self, vel):
        return self.dax * 0.5 * (self.flow.d_ratio[:-1] + self.flow.d_ratio[1:])

    def _transport_fluxes(self, c, vel):
        """Species molar fluxes across axial/radial FV faces [mol/m2/s]."""
        adv = self._convective_flux(c,vel)
        dax = np.zeros_like(adv)
        cin=self.active_inlet_concentrations_mol_m3[:,None]
        if self.flow.inlet_flow_mode == 'fixed_molar_flow':
            # The combined inlet species flux is already imposed in `adv`.
            # Do not add Dirichlet diffusive influx: that would destroy the
            # prescribed molar feed and over-specify the inlet boundary.
            dax[:,0,:] = 0.
        else:
            dax[:,0,:]=2*self.eps*self.dax*(cin-c[:,0,:])/self.dz
        dax[:,1:-1,:]=self.eps*self._axial_dispersion_faces(vel)*(c[:,:-1,:]-c[:,1:,:])/self.dz
        # outlet Neumann, so no axial diffusive flux there
        f=(self.r_edges[1:-1]-self.r[:-1])/self.radial_center_distances
        rad = np.zeros((self.ns,self.nz,self.nr+1))
        rad[:,:,1:-1]=self.eps*self.dr_species*((1-f)*self.flow.d_ratio[:,:-1]+f*self.flow.d_ratio[:,1:])*(c[:,:,:-1]-c[:,:,1:])/self.radial_center_distances
        return adv,dax,rad

    def _divergence(self, axial_faces, radial_faces):
        """Return -div(flux) in FV cells, with radial cylindrical area factors."""
        return ((axial_faces[...,:-1,:]-axial_faces[...,1:,:])/self.dz
                +(2*self.r_edges[:-1]*radial_faces[...,:,:-1]
                  -2*self.r_edges[1:]*radial_faces[...,:,1:]) /
                self.radial_denominator)

    def _temperature_faces(self, t, vel):
        # For convective enthalpy, take upwind T of the same flux; for molecular
        # species diffusion, use midpoint face T. Reverse flow uses reservoir T.
        t_adv=np.empty((self.nz+1,self.nr))
        t_adv[0]=self.frozen.inlet_temperature_K if vel[0]>=0 else t[0]
        t_adv[1:-1]=np.where(vel[1:-1,None]>=0,t[:-1],t[1:])
        t_adv[-1]=t[-1] if vel[-1]>=0 else self.frozen.inlet_temperature_K
        t_diff=np.empty_like(t_adv)
        t_diff[0]=0.5*(self.frozen.inlet_temperature_K+t[0])
        t_diff[1:-1]=0.5*(t[:-1]+t[1:])
        t_diff[-1]=t[-1]
        t_rad=np.empty((self.nz,self.nr+1))
        t_rad[:,0]=t[:,0]
        # Physical linear interpolation to off-midpoint faces on graded grids.
        fraction=(self.r_edges[1:-1]-self.r[:-1])/self.radial_center_distances
        t_rad[:,1:-1]=(1-fraction)*t[:,:-1]+fraction*t[:,1:]
        t_rad[:,-1]=t[:,-1]
        return t_adv,t_diff,t_rad

    axial_thermal_conductivity_model = 'specchia'

    def axial_conductivities(self, c, cp, u_face):
        """Local stagnant and velocity-dependent axial conductivity [W/m/K].

        A zero configured coefficient disables axial conduction. The scaled
        option is the same local-property closure as the 2D workflow.
        """
        if self.lax == 0.0:
            return np.zeros_like(c[0]), np.zeros_like(c[0])
        if self.axial_thermal_conductivity_model == 'scaled':
            return self.lax * self.flow.k_ratio, np.zeros_like(c[0])
        rho_cp_gas = np.sum(np.maximum(c, 0.0) * cp, axis=0)
        k_gas = self.flow.transport.reference[1] * self.flow.k_ratio


        u_cell = (0.5 * (u_face[:-1] + u_face[1:])).reshape(self.nz, -1)

        # Specchia et al. (1980), doi:10.1080/00986448008935916.
        k_static = k_gas * (
            self.eps
            + (1.0 - self.eps)
            / (0.312 * self.eps**2.32 + (2.0 / 3.0) * k_gas / self.k_pellet)
        )
        k_dispersion = (
            rho_cp_gas * np.where(u_cell.real >= 0, u_cell, -u_cell) * self.d_particle
            / (2.0 * (1.0 + 19.4 * (self.d_particle / self.d_tube)**2))
        )
        return k_static, k_dispersion

    def terms(self, c, t):
        """Compute conservative species RHS, internal-energy flux RHS, local thermo.

        Returned energy_rhs = dU/dt [W/m3] from boundary enthalpy transport,
        thermal conduction, and wall heat exchange. Reaction enthalpy is
        already implicit in dU/dt and species sources.
        """
        snap=self.flow.snapshot(c,t)
        self.last_flow_snapshot=snap
        adv,dax,rad=self._transport_fluxes(c,snap.face_velocity_m_s)
        spec_flux_z=adv+dax
        dc_cons=self._divergence(spec_flux_z,rad)
        sources,_=self.reaction_sources(c,t,snap.axial_pressure_Pa)
        dc_dt=(dc_cons+sources)/self.eps

        tadv,tdiff,trad=self._temperature_faces(t,snap.face_velocity_m_s)
        hadv,_=self.thermo(tadv)
        hdiff,_=self.thermo(tdiff)
        hrad,_=self.thermo(trad)
        hflux_z=np.sum(hadv*adv+hdiff*dax,axis=0)
        hflux_r=np.sum(hrad*rad,axis=0)

        # Positive axial flux points downstream, positive radial points outward.
        h, cp = self.thermo(t)
        k_static, k_dispersion = self.axial_conductivities(c, cp, snap.face_velocity_m_s)
        k_ax = k_static + k_dispersion

        qcond_z = np.zeros_like(hflux_z)
        if self.flow.inlet_flow_mode != "fixed_molar_flow":
            qcond_z[0] = (
                2.0 * k_ax[0] * (self.frozen.inlet_temperature_K - t[0]) / self.dz
            )

        k_ax_face = 0.5 * (k_ax[:-1] + k_ax[1:])
        qcond_z[1:-1] = k_ax_face * (t[:-1] - t[1:]) / self.dz
        f=(self.r_edges[1:-1]-self.r[:-1])/self.radial_center_distances
        qcond_r=np.zeros_like(hflux_r)
        qcond_r[:,1:-1]=self.lr*((1-f)*self.flow.k_ratio[:,:-1]+f*self.flow.k_ratio[:,1:])*(t[:,:-1]-t[:,1:])/self.radial_center_distances

        qwall=np.zeros_like(t)
        qwall[:,-1]=self.wall_h_eff*self.wall_av*(self.twall-t[:,-1])
        energy_rhs=self._divergence(hflux_z+qcond_z,hflux_r+qcond_r)+qwall
        u=h-RGAS*t[None,:,:]
        heat_capacity=self.solid_storage(t)+self.eps*np.sum(np.maximum(c,0.0)*(cp-RGAS),axis=0)
        if np.any(heat_capacity<=0):
            raise ValueError('Nonpositive volumetric heat capacity in energy RHS')
        dt_dt=(energy_rhs-self.eps*np.sum(u*dc_dt,axis=0))/heat_capacity
        self.last_energy_terms=dict(energy_rhs=energy_rhs.copy(),
                                    species_rhs=dc_dt.copy(),
                                    wall_W_m3=qwall.copy(),
                                    solid_and_gas_cv=heat_capacity.copy())
        return dc_dt,dt_dt

    def __call__(self,t,y):
        c,temp=unpack_state(y,self.ns,self.nz,self.nr)
        dc,dt=self.terms(c,temp)
        return pack_state(dc,dt)

    def internal_energy_density(self,c,t):
        """Gas plus solid U [J/m3 bed]; Tref=0 for constant-cp solid."""
        h,_=self.thermo(t)
        return (self.eps*np.sum(c*(h-RGAS*t[None,:,:]),axis=0)
                +self.solid_storage(t, integrated=True))


__all__=['EnthalpyErgunEOSSpatialRHS']
