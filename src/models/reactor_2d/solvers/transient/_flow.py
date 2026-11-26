"""Reduced compressible packed-bed flow closure.

Gas-phase pressure is derived at each cell from ideal gas EOS; the r-area-
averaged pressure supplies the axial Ergun momentum closure. Surface velocity
is obtained algebraically at axial faces from pressure gradients. Species
accumulation ensures conservative mass accounting, including gas storage.

This is NOT full (r,z) Navier-Stokes and neglects radial momentum and inertia.
For nonisothermal/reactive operation, the approximate energy equation is NOT
thermodynamically complete (no pressure work / enthalpy-accumulation coupling).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from .....chemistry.local_transport import LocalGasTransport
from .....chemistry import RGAS, MixtureState


@dataclass(frozen=True)
class FlowSnapshot:
    axial_pressure_Pa: np.ndarray    # (Nz,), r-weighted pressure
    cell_pressure_Pa: np.ndarray     # (Nz,Nr) pressure from local ideal gas
    face_velocity_m_s: np.ndarray   # (Nz+1,) superficial u at axial faces
    radial_pressure_spread_relative: float
    inlet_pressure_Pa: float = float('nan')  # dynamically solved in fixed-flow mode


class ErgunEOSFlow:
    def __init__(self, model, nz: int, nr: int, radial_weights: np.ndarray,
                 outlet_pressure_Pa: float | None):
        self.model = model
        self.transport = LocalGasTransport(model)
        geom = model.inputs.geometry
        inlet = model.inputs.inlet
        cfg = model.inputs.grid.transient_mol
        self.inlet_flow_mode = getattr(cfg, 'inlet_flow_mode', 'fixed_pressure')
        if self.inlet_flow_mode not in ('fixed_pressure', 'fixed_molar_flow'):
            raise ValueError('inlet_flow_mode must be fixed_pressure or fixed_molar_flow')
        if self.inlet_flow_mode == 'fixed_molar_flow':
            if cfg.energy_model not in ('two_temperature', 'enthalpy'):
                raise ValueError('fixed_molar_flow is requires two_temperature or enthalpy energy model')
            if cfg.inlet_step_time_s is not None:
                raise ValueError('fixed_molar_flow does not yet support inlet composition steps')
        self.nz, self.nr = nz, nr
        self.length = geom.length_m
        self.dz = self.length / nz
        self.pin = float(inlet.pressure_Pa)
        self.temperature_in = float(inlet.temperature_K)
        self.xin = np.array([inlet.normalized_mole_fractions().get(n,0.0)
                             for n in model.species_order])
        # Copy: the input belongs to the FVM geometry (physical r_edge^2 differences).
        # In-place normalisation would silently corrupt every radial divergence and
        # wall area/volume term in the spatial RHS.
        self.weights = np.array(radial_weights, dtype=float, copy=True)
        self.weights /= np.sum(self.weights)
        self.masses = np.array([model.catalog.species[n].molecular_weight_kg_per_mol
                                for n in model.species_order])
        props = model.catalog.mixture_properties(MixtureState(
            self.pin, self.temperature_in, inlet.normalized_mole_fractions()
        ))
        self.rho_in = float(props.density_kg_per_m3)
        self.mu = float(props.viscosity_Pa_s)  # constant μ for frozen-property flow
        self.molar_mass_in = float(props.molecular_weight_kg_per_mol)
        self.nominal_molar_flow_mol_s = float(inlet.total_molar_flow_mol_per_s)
        self.cross_section_area_m2 = float(geom.cross_section_area_m2)
        self.target_molar_flux_mol_m2_s = (self.nominal_molar_flow_mol_s
                                           / self.cross_section_area_m2)
        eps = geom.bed_porosity
        dp = geom.particle_diameter_m
        if not (0 < eps < 1 and dp > 0 and self.mu > 0 and self.rho_in > 0):
            raise ValueError('Invalid packed-bed inputs for Ergun closure')
        # Ergun (1952), Chemical Engineering Progress 48(2), 89–94.
        self.a = 150.0 * (1.0-eps)**2*self.mu/(dp**2*eps**3)
        self.b0 = 1.75 * (1.0-eps)/(dp*eps**3)
        # For constant T, composition, and mass flux G, P dP/dz=-K.
        gin = inlet.total_molar_flow_mol_per_s*self.molar_mass_in/geom.cross_section_area_m2
        self.K = (self.a*gin + self.b0*gin**2) * RGAS*self.temperature_in/self.molar_mass_in
        p2 = self.pin**2 - 2*self.K*self.length
        if outlet_pressure_Pa is None:
            if p2 <= 0:
                raise ValueError(
                    'Inlet flow is incompatible with positive outlet pressure in the '
                    'isothermal Ergun estimate; reduce Ftot0 or change bed geometry/pressure. '
                    f'P_in={self.pin:.4g} Pa, P_out^2 estimate={p2:.4g} Pa^2.'
                )
            self.pout = float(np.sqrt(p2))
        else:
            self.pout = float(outlet_pressure_Pa)
            if not (np.isfinite(self.pout) and 0 < self.pout < self.pin):
                raise ValueError('Require finite 0 < outlet_pressure_Pa < inlet pressure')

    def initial_fields(self, nz: int, nr: int) -> tuple[np.ndarray, np.ndarray]:
        # Analytic initial pressure estimate exists only when outlet P is inferred
        # from the matching target mass flux; otherwise start with linear P.
        z = (np.arange(nz)+0.5)*self.length/nz
        if np.isclose(self.pout**2, self.pin**2 - 2*self.K*self.length, rtol=1e-10):
            p = np.sqrt(self.pin**2-2*self.K*z)
        else:
            p = self.pin+(self.pout-self.pin)*z/self.length
        t = np.full((nz,nr),self.temperature_in)
        c = (self.xin[:,None,None]*p[None,:,None] /
             (RGAS*self.temperature_in)) * np.ones((1,1,nr))
        return c,t

    @staticmethod
    def _ergun_velocity(pressure_drop_per_m, rho, a, b0):
        # Solve a*u + b0*rho*u*|u| = pressure_drop_per_m stably.
        pressure_drop_per_m = np.asarray(pressure_drop_per_m)
        b = b0*np.maximum(rho,1e-15)
        return 2.0*pressure_drop_per_m / (a+np.sqrt(a*a+4.0*b*np.abs(pressure_drop_per_m)))

    def _fixed_flow_inlet_pressure(self, first_cell_pressure, first_cell_density, drag=None):
        """Compute P_in from Ergun half-cell with prescribed inlet molar flow.

        u_in = F_in R T_in / (A P_in), rho_in = P_in M_in/(R T_in).
        P_in - P_cell0 = (dz/2)*(a*u_in + b0*rho_face*u_in**2),
        rho_face=(rho_in+rho_cell0)/2. Positive-flow solution is monotone.
        """
        drag = self.a if drag is None else drag
        pcell = float(first_cell_pressure)
        rho_cell = float(first_cell_density)
        if not np.isfinite(pcell) or pcell <= 0 or not np.isfinite(rho_cell):
            raise ValueError('Fixed-flow inlet requires positive finite cell P and density')
        f_rt = self.target_molar_flux_mol_m2_s * RGAS * self.temperature_in
        half_dz = .5 * self.dz

        def residual(pin):
            vel = f_rt / pin
            rho_feed = pin * self.molar_mass_in / (RGAS*self.temperature_in)
            rho_face = .5 * (rho_feed + max(rho_cell, 1e-10))
            return pin - pcell - half_dz*(drag*vel + self.b0*rho_face*vel*vel)

        lower = pcell
        upper = max(float(self.pin), 1.01*pcell)
        for _ in range(64):
            if residual(upper) > 0:
                break
            upper *= 2.
        else:
            raise ValueError('Could not bracket the Ergun fixed-flow inlet pressure')
        p_in = float(brentq(residual, lower, upper, xtol=1e-7, rtol=1e-12))
        return p_in, float(f_rt/p_in)

    def snapshot(self, c: np.ndarray, t: np.ndarray) -> FlowSnapshot:
        # Positive-only regularisation is confined to the EOS / momentum closure,
        # not the conserved state update, to handle BDF trial iterates.
        c_eval = np.maximum(c,0.0)
        t_eval = np.maximum(t,250.0)
        p_cell = RGAS*t_eval*np.maximum(np.sum(c_eval,axis=0),1e-12)
        p_z = np.sum(p_cell*self.weights[None,:],axis=1)
        rho = np.sum(c_eval*self.masses[:,None,None],axis=0)
        rho_z = np.maximum(np.sum(rho*self.weights[None,:],axis=1),1e-10)
        rho_faces = np.empty(self.nz+1)
        rho_faces[0] = 0.5*(self.rho_in+rho_z[0])
        rho_faces[1:-1] = 0.5*(rho_z[:-1]+rho_z[1:])
        rho_faces[-1] = rho_z[-1]
        mu_ratio, self.k_ratio, self.d_ratio = self.transport.ratios(c_eval, t_eval)
        drag = self.a * (mu_ratio @ self.weights)
        faces = np.r_[0.5*(self.a+drag[0]), 0.5*(drag[:-1]+drag[1:]), drag[-1]]
        grad = np.empty(self.nz+1)
        if self.inlet_flow_mode == 'fixed_molar_flow':
            pin_now, u_in = self._fixed_flow_inlet_pressure(p_z[0], rho_z[0], faces[0])
            rho_feed = pin_now*self.molar_mass_in/(RGAS*self.temperature_in)
            rho_faces[0] = .5*(rho_feed+rho_z[0])
        else:
            pin_now = self.pin
        grad[0]=(pin_now-p_z[0])/(0.5*self.dz)
        grad[1:-1]=(p_z[:-1]-p_z[1:])/self.dz
        grad[-1]=(p_z[-1]-self.pout)/(0.5*self.dz)
        u = self._ergun_velocity(grad,rho_faces,faces,self.b0)
        if self.inlet_flow_mode == 'fixed_molar_flow':
            u[0] = u_in  # avoid tiny root-finding roundoff in the imposed flux
        spread = np.max(np.abs(p_cell-p_z[:,None])/np.maximum(p_z[:,None],1.0))
        return FlowSnapshot(p_z,p_cell,u,float(spread),float(pin_now))


__all__ = ['ErgunEOSFlow','FlowSnapshot']
