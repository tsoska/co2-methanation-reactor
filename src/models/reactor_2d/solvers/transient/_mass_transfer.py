"""quasi-steady, constant-pressure gas-film mass-transfer closure.

Local reaction extent r [mol/m3-catalyst/s] is solved from the *algebraic*
film/reaction balance. For a single stoichiometric reaction, species source
S_i=(1-eps)*nu_i*r in mol/m3-bed/s. The equimolar-reference film closure is

    S_i = k_m*a_s*(C_s,i - C_b,i) + x_b,i*sum_j S_j.

Thus C_s,i=C_b,i+(1-eps)*r*(nu_i-x_b,i*sum(nu))/(k_m*a_s).
The Stefan/bulk-molar-flow correction ensures sum_i(C_s,i)=sum_i(C_b,i),
so the surface mole fractions are compatible with the same gas pressure and
film temperature. Equal prescribed k_m for all species is only a FIRST
approximation; real multicomponent Maxwell-Stefan transport and pellet pore
transport are NOT included. The film itself is isothermal (at gas T) although
reaction kinetics uses solid T. No surface storage or adsorption is modeled.

The scalar root is bracketed by concentrations >=0 for both forward and reverse
reaction; the catalytic source is then strictly stoichiometric and conserved.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from .....chemistry import MixtureState


@dataclass(frozen=True)
class FilmResult:
    sources_mol_m3_bed_s: np.ndarray     # (Ns,Nz,Nr)
    rate_mol_m3_catalyst_s: np.ndarray  # (Nz,Nr)
    surface_concentrations_mol_m3: np.ndarray  # (Ns,Nz,Nr)
    max_relative_surface_change: float


class QuasiSteadyGasFilm:
    """Identical species film transfer coefficients, with Stefan correction."""

    def __init__(self, model, mass_transfer_m_s: float, pellet=None):
        self.model = model
        self.pellet = pellet
        geom = model.inputs.geometry
        self.eps = float(geom.bed_porosity)
        if not (0 < self.eps < 1) or geom.particle_diameter_m <= 0:
            raise ValueError('Film model needs positive pellet diameter and 0<eps<1')
        self.km = float(mass_transfer_m_s)
        if not np.isfinite(self.km) or self.km <= 0:
            raise ValueError('gas_solid_mass_transfer_m_s must be finite and >0 in film mode')
        self.aspecific = 6.0 * (1.0-self.eps)/geom.particle_diameter_m
        self.kav = self.km*self.aspecific  # [1/s]
        self.nu = np.asarray(model.stoichiometric_vector,dtype=float)
        self.names = tuple(model.species_order)

    def _rate(self, surface_c: np.ndarray, solid_t: float, pressure: float) -> float:
        ctot = float(np.sum(surface_c))
        if ctot <= 0:
            return 0.0
        fractions = {name: float(max(val,0.0)/ctot)
                     for name,val in zip(self.names,surface_c)}
        state = MixtureState(pressure_Pa=float(pressure),
                             temperature_K=float(max(solid_t,250.0)),
                             mole_fractions=fractions)
        rate=float(self.model.kinetics.rate(state).net_rate_mol_per_m3_s)
        if self.pellet is not None:
            eta,_=self.pellet.correction(surface_c,rate)
            rate*=eta
        return rate

    def _cell(self, bulk: np.ndarray, solid_t: float, pressure: float):
        bulk = np.maximum(np.asarray(bulk,dtype=float),0.0)
        total = float(np.sum(bulk))
        if total <= 0:
            return 0.0, bulk.copy()
        mole_fraction = bulk/total
        slope = (1.0-self.eps)*(self.nu-self.nu.sum()*mole_fraction)/self.kav
        # C_surface(r) = C_bulk + slope*r. Finite physical interval includes r=0.
        lo,hi = -np.inf,np.inf
        for conc,s in zip(bulk,slope):
            if s > 1e-18:
                lo=max(lo,-float(conc/s))
            elif s < -1e-18:
                hi=min(hi,float(conc/-s))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo > hi + 1e-10:
            raise RuntimeError('Film stoichiometry lacks a finite feasible concentration range')

        def residual(r):
            surf = np.maximum(bulk+slope*r,0.0)  # only floating point boundary rounding
            return float(r-self._rate(surf,solid_t,pressure))

        flo,fhi = residual(lo),residual(hi)
        if flo>1e-8 or fhi<-1e-8:
            raise RuntimeError('No physical gas-film/kinetics root inside nonnegative surface-concentration interval')
        if abs(flo)<1e-10:
            root=lo
        elif abs(fhi)<1e-10:
            root=hi
        else:
            root=float(brentq(residual,lo,hi,xtol=1e-10,rtol=1e-9,maxiter=80))
        surface=np.maximum(bulk+slope*root,0.0)
        return root,surface

    def evaluate(self, bulk_c: np.ndarray, solid_t: np.ndarray,
                 pressure_by_z: np.ndarray) -> FilmResult:
        c=np.asarray(bulk_c,dtype=float)
        temp=np.asarray(solid_t,dtype=float)
        p=np.asarray(pressure_by_z,dtype=float)
        ns,nz,nr=c.shape
        if ns!=len(self.nu) or temp.shape!=(nz,nr) or p.shape!=(nz,):
            raise ValueError('Film source fields have inconsistent shapes')
        if not np.isfinite(c).all() or not np.isfinite(temp).all() or not np.isfinite(p).all():
            raise ValueError('Film source fields must be finite')
        surf=np.empty_like(c)
        rate=np.empty_like(temp)
        for z in range(nz):
            for r in range(nr):
                rate[z,r],surf[:,z,r]=self._cell(c[:,z,r],temp[z,r],p[z])
        sources=(1-self.eps)*self.nu[:,None,None]*rate[None,:,:]
        max_relative=float(np.max(np.abs(surf-np.maximum(c,0.)) /
                                  np.maximum(np.sum(np.maximum(c,0.),axis=0,keepdims=True),1e-30)))
        return FilmResult(sources,rate,surf,max_relative)


__all__=['FilmResult','QuasiSteadyGasFilm']
