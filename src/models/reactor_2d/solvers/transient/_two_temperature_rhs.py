"""physically timed, continuum gas/solid two-temperature reactor.

This is an initial energy-conservative LTNE closure, NOT a particle-resolved
model. Gas species reside in bed voids and react at catalyst temperature T_s.
Reaction energy allocation can use u_i(T_g) [legacy],
h_i(T_s) [enthalpy convention], or h_i at the donor side of a
gas/solid species transfer [donor-side convention].
Both allocations conserve total gas-internal+solid energy at the FVM level;
neither choice alone validates pressure work or the near-interface model.

Gas-solid interface transfer H(T_s-T_g) uses H=h_gs*a_gs per bed volume.
All existing effective axial/radial thermal conductivity and the wall Robin
cooling are assigned to the solid (a deliberate first-stage closure).
Gas thermal transport is via species enthalpy fluxes; gas conductive heat flux
is not included independently at this stage. Gas momentum remains quasi-steady
radial-average EOS / Ergun with no separate radial momentum PDE.

Boundary: gas inlet C,T_g fixed; solid axial conduction sees insulated outlet
and Dirichlet inlet T_s=T_in (provisional catalyst-end boundary condition).
Stage 8 optional quasi-steady gas-film mass transfer, with Stage 9 optional
first-order spherical Thiele surrogate for pellet effectiveness (not a pellet PDE).
"""
from __future__ import annotations
import numpy as np
from scipy.sparse import lil_matrix
from .....chemistry import RGAS
from ._enthalpy_rhs import EnthalpyErgunEOSSpatialRHS
from ._two_temperature_state import pack_two_temperature, unpack_two_temperature
from ._mass_transfer import QuasiSteadyGasFilm
from ._pellet import SphericalPelletEffectiveness
from ._pellet_fvm_coupled import CoupledNonlinearPelletFVM


class TwoTemperatureErgunEOSSpatialRHS(EnthalpyErgunEOSSpatialRHS):
    def __init__(self, model, *, reaction_enabled=True, outlet_pressure_Pa=None):
        super().__init__(model,reaction_enabled=reaction_enabled,
                         outlet_pressure_Pa=outlet_pressure_Pa)
        cfg=model.inputs.grid.transient_mol
        self.hgs_av=float(cfg.gas_solid_heat_transfer_W_m3_K)
        self.reaction_energy_split=cfg.reaction_energy_split
        if self.reaction_energy_split not in ("internal", "enthalpy", "donor_enthalpy"):
            raise ValueError('reaction_energy_split must be internal, enthalpy or donor_enthalpy')
        if not np.isfinite(self.hgs_av) or self.hgs_av < 0:
            raise ValueError('gas_solid_heat_transfer_W_m3_K must be finite and >=0')
        ts0=cfg.initial_solid_temperature_K
        if ts0 is not None and (not np.isfinite(ts0) or ts0<=0):
            raise ValueError('initial_solid_temperature_K must be positive/finite or None')
        self.initial_solid_temperature_K=(None if ts0 is None else float(ts0))
        self.last_exchange_W_m3=None
        self.last_reaction_solid_heat_W_m3=None
        self.last_gas_pressure_rate_Pa_s=None
        self.last_gas_enthalpy_accumulation_W_m3=None
        self.last_gas_internal_energy_accumulation_W_m3=None
        self.last_pressure_identity_residual_W_m3=None
        self.last_reaction_gas_energy_W_m3=None
        if cfg.mass_transfer_model not in ("none", "film"):
            raise ValueError('mass_transfer_model must be none or film')
        self.mass_transfer_model=cfg.mass_transfer_model
        if cfg.pellet_model not in ("none", "spherical_first_order", "spherical_fvm"):
            raise ValueError('pellet_model must be none, spherical_first_order or spherical_fvm')
        self.pellet=(SphericalPelletEffectiveness(model,cfg.pellet_effective_diffusivity_m2_s)
                     if cfg.pellet_model=='spherical_first_order' else None)
        self.film=(QuasiSteadyGasFilm(model,cfg.gas_solid_mass_transfer_m_s,pellet=self.pellet)
                   if cfg.mass_transfer_model=="film" else None)
        self.last_film_result=None
        self.last_pellet_result=None
        self.pellet_fvm=(CoupledNonlinearPelletFVM(
            model,diffusivity_m2_s=cfg.pellet_effective_diffusivity_m2_s,
            n_radial_cells=cfg.pellet_fvm_radial_cells,
            mass_transfer_m_s=(cfg.gas_solid_mass_transfer_m_s
                              if cfg.mass_transfer_model=='film' else None),
            fast_kinetics=cfg.pellet_fvm_fast_kinetics,
            fast_jacobian=cfg.pellet_fvm_fast_jacobian,
            warm_start=cfg.pellet_fvm_warm_start)
            if cfg.pellet_model=='spherical_fvm' else None)
        self.last_pellet_fvm_result=None

    def reaction_sources(self, c, temp, pressure_by_z=None):
        """Return bed-volume sources using optional film and/or pellet corrections."""
        self.last_pellet_result=None
        self.last_pellet_fvm_result=None
        if self.pellet_fvm is not None and self.reaction_enabled:
            if pressure_by_z is None:
                raise ValueError("Pellet FVM requires axial pressure")
            result=self.pellet_fvm.evaluate(c,temp,pressure_by_z)
            self.last_pellet_fvm_result=result
            self.last_rate_mol_m3_s=result.rate_mol_m3_catalyst_s.copy()
            sources=((1-self.eps)*self.model.stoichiometric_vector[:,None,None]
                     *result.rate_mol_m3_catalyst_s[None,:,:])
            if self.mass_transfer_model=="film":
                from ._mass_transfer import FilmResult
                self.last_film_result=FilmResult(
                    sources_mol_m3_bed_s=sources,
                    rate_mol_m3_catalyst_s=result.rate_mol_m3_catalyst_s,
                    surface_concentrations_mol_m3=result.surface_concentrations_mol_m3,
                    max_relative_surface_change=float(np.max(
                        np.abs(result.surface_concentrations_mol_m3-c)/
                        np.maximum(np.sum(c,axis=0,keepdims=True),1e-30))))
            else:
                self.last_film_result=None
            return sources,np.zeros_like(temp)
        if not self.reaction_enabled or (self.film is None and self.pellet is None):
            self.last_film_result=None
            return super().reaction_sources(c,temp,pressure_by_z)
        if pressure_by_z is None:
            raise ValueError('Film/pellet kinetics requires axial pressure values')
        p=np.asarray(pressure_by_z,dtype=float)
        if self.film is not None:
            result=self.film.evaluate(c,temp,p)
            self.last_film_result=result
            rate=result.rate_mol_m3_catalyst_s.copy()
            if self.pellet is not None:
                self.last_pellet_result=self.pellet.evaluate(
                    result.surface_concentrations_mol_m3,temp,p)
        else:
            self.last_film_result=None
            self.last_pellet_result=self.pellet.evaluate(c,temp,p)
            rate=self.last_pellet_result.effective_rate_mol_m3cat_s
        self.last_rate_mol_m3_s=rate.copy()
        sources=(1-self.eps)*self.model.stoichiometric_vector[:,None,None]*rate[None,:,:]
        return sources,np.zeros_like(temp)

    def initial_two_temperature_fields(self):
        c,t_g=self.initial_fields()
        t_s=t_g.copy()
        if self.initial_solid_temperature_K is not None:
            t_s[:]=self.initial_solid_temperature_K
        return c,t_g,t_s

    def terms_two_temperature(self,c,t_g,t_s):
        """Return time derivatives for C,Tg,Ts and conserve U_g+U_s."""
        snap=self.flow.snapshot(c,t_g)
        self.last_flow_snapshot=snap
        adv,dax,rad=self._transport_fluxes(c,snap.face_velocity_m_s)
        src,_=self.reaction_sources(c,t_s,snap.axial_pressure_Pa)
        dc=(self._divergence(adv+dax,rad)+src)/self.eps

        # Transport molar enthalpy with the SAME face fluxes as the species.
        tadv,tdiff,trad=self._temperature_faces(t_g,snap.face_velocity_m_s)
        hadv,_=self.thermo(tadv)
        hdiff,_=self.thermo(tdiff)
        hrad,_=self.thermo(trad)
        hflux_z=np.sum(hadv*adv+hdiff*dax,axis=0)
        hflux_r=np.sum(hrad*rad,axis=0)
        gas_transport=self._divergence(hflux_z,hflux_r)

        # Solid conduction: spatial effective k as in the original reactor.
        qz=np.zeros((self.nz+1,self.nr))
        qz[0]=2*self.lax*(self.frozen.inlet_temperature_K-t_s[0])/self.dz
        qz[1:-1]=self.lax*(t_s[:-1]-t_s[1:])/self.dz
        qr=np.zeros((self.nz,self.nr+1))
        qr[:,1:-1]=self.lr*(t_s[:,:-1]-t_s[:,1:])/self.radial_center_distances
        solid_conduction=self._divergence(qz,qr)
        wall=np.zeros_like(t_s)
        wall[:,-1]=self.wall_h_eff*self.wall_av*(self.twall-t_s[:,-1])

        h,cp=self.thermo(t_g)
        u=h-RGAS*t_g[None,:,:]  # ideal-gas internal energy incl. formation
        if self.reaction_energy_split == "internal":
            # internal-energy exchange, evaluated at bulk gas T.
            # This gives dTg/dt|reaction=0 in a closed, zero-flow cell initially.
            chemical_gas_source=np.sum(u*src,axis=0)
        elif self.reaction_energy_split == "enthalpy":
            # all interface species enthalpies evaluated at T_s.
            h_surface,_=self.thermo(t_s)
            chemical_gas_source=np.sum(h_surface*src,axis=0)
        else:
            # donor-side interfacial species-enthalpy convention:
            #   S_i < 0: species goes from bulk gas to reacting solid at T_g
            #   S_i > 0: species is released from reacting solid to gas at T_s.
            # Source and sink are *exact* opposites for energy conservation.
            # This is a model-form assumption, NOT a resolved gas film.
            h_surface,_=self.thermo(t_s)
            h_donor=np.where(src>=0.0,h_surface,h)
            chemical_gas_source=np.sum(h_donor*src,axis=0)
        heat_to_gas=self.hgs_av*(t_s-t_g)
        self.last_exchange_W_m3=heat_to_gas.copy()
        self.last_reaction_gas_energy_W_m3=chemical_gas_source.copy()
        self.last_reaction_solid_heat_W_m3=(-chemical_gas_source).copy()

        gas_energy=gas_transport+heat_to_gas+chemical_gas_source
        solid_energy=solid_conduction+wall-heat_to_gas-chemical_gas_source
        gas_cv=self.eps*np.sum(np.maximum(c,0.0)*(cp-RGAS),axis=0)
        if not np.isfinite(gas_cv).all() or np.any(gas_cv<=0):
            raise ValueError('Nonpositive/invalid gas heat capacity')
        dt_g=(gas_energy-self.eps*np.sum(u*dc,axis=0))/gas_cv
        dt_s=solid_energy/self.solid_rho_cp

        # Exact thermodynamic identity for ideal-gas inventory in fixed porosity:
        # H_g = U_g + eps*P, P = R*Tg*sum_i(C_i).
        # In differential form:
        #   dH_g/dt - eps*dP/dt = dU_g/dt.
        # This does NOT add an independent pressure-work source: doing that in
        # the conservative U formulation would double count it. Track the
        # terms to make this independently auditable for reactive transients.
        total_c=np.sum(c,axis=0)
        total_dc=np.sum(dc,axis=0)
        dP=RGAS*(total_c*dt_g+t_g*total_dc)
        dHg=self.eps*(np.sum(h*dc,axis=0)+
                       np.sum(c*cp,axis=0)*dt_g)
        dUg=self.eps*np.sum(u*dc,axis=0)+gas_cv*dt_g
        self.last_gas_pressure_rate_Pa_s=dP.copy()
        self.last_gas_enthalpy_accumulation_W_m3=dHg.copy()
        self.last_gas_internal_energy_accumulation_W_m3=dUg.copy()
        self.last_pressure_identity_residual_W_m3=(dHg-self.eps*dP-dUg)
        return dc,dt_g,dt_s

    def __call__(self,t,y):
        c,tg,ts=unpack_two_temperature(y,self.ns,self.nz,self.nr)
        dc,dtg,dts=self.terms_two_temperature(c,tg,ts)
        return pack_two_temperature(dc,dtg,dts)

    def total_energy_density(self,c,tg,ts):
        h,_=self.thermo(tg)
        return self.eps*np.sum(c*(h-RGAS*tg[None,:,:]),axis=0)+self.solid_rho_cp*ts

    def jac_sparsity(self):
        """Superset of the two-temperature EOS/Ergun/pellet couplings.

        Solid reaction energy depends on the axial mean EOS pressure passed
        to the pellet kinetics. Pressure in an axial layer depends on *all*
        radial gas concentrations and gas temperatures in that layer, not
        solely the cell directly under the solid-energy residual. Omitting
        these entries misinforms SciPy's colored finite-difference Jacobian.
        """
        orig=super().jac_sparsity().tocoo()
        block=self.nz*self.nr
        nold=(self.ns+1)*block
        size=nold+block
        s=lil_matrix((size,size),dtype=np.int8)
        s[orig.row,orig.col]=1
        for z in range(self.nz):
            for r in range(self.nr):
                k=z*self.nr+r
                solid=nold+k
                local=[a*block+k for a in range(self.ns+1)]
                # rate depends on catalyst temperature; both equations exchange
                s[local,solid]=1
                s[solid,local]=1
                # EOS pressure p(z) -> local pellet rate -> solid energy.
                pressure_sources=[a*block+z*self.nr+rr
                                  for a in range(self.ns+1) for rr in range(self.nr)]
                s[solid,pressure_sources]=1
                s[solid,solid]=1
                if z>0:s[solid,nold+k-self.nr]=1
                if z<self.nz-1:s[solid,nold+k+self.nr]=1
                if r>0:s[solid,solid-1]=1
                if r<self.nr-1:s[solid,solid+1]=1
        return s.tocsr()

__all__=['TwoTemperatureErgunEOSSpatialRHS']
