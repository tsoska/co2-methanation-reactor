"""analytical spherical-pellet Thiele effectiveness (first-order surrogate).

For the local surrogate r=k*C_lim (volumetric per catalyst) and uniform D_eff,
steady spherical diffusion/reaction gives phi=R*sqrt(k/D_eff) and
eta=(3/phi**2)*(phi*coth(phi)-1).  The local k=r_intrinsic/C_lim
is *inferred* from the original nonlinear multi-species kinetic law.
This approximation is NOT a numerical solution of the nonlinear multicomponent
intraparticle reaction-diffusion equations, or a pore-species balance, and it
omits pore pressure variations, pellet thermal gradients, and pore storage.
It is a reduced-order effectiveness correction suitable for sensitivity tests.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .....chemistry import MixtureState


def spherical_effectiveness(phi: float | np.ndarray) -> float | np.ndarray:
    """Stable first-order sphere effectiveness for phi>=0."""
    a=np.asarray(phi,dtype=float)
    if not np.all(np.isfinite(a)) or np.any(a<0):
        raise ValueError('Thiele modulus must be finite and nonnegative')
    result=np.empty_like(a)
    small=a<0.05
    x=a[small]
    result[small]=1.0-x*x/15.0+2.0*x**4/315.0-x**6/1575.0
    x=a[~small]
    result[~small]=3.0*(x/np.tanh(x)-1.0)/(x*x)
    return float(result) if a.ndim==0 else result


@dataclass(frozen=True)
class PelletResult:
    effective_rate_mol_m3cat_s: np.ndarray  # (Nz,Nr)
    intrinsic_rate_mol_m3cat_s: np.ndarray  # (Nz,Nr)
    effectiveness: np.ndarray  # (Nz,Nr)
    thiele_modulus: np.ndarray  # (Nz,Nr)


class SphericalPelletEffectiveness:
    """Locally linearized first-order effectiveness for a single reaction."""
    def __init__(self, model, effective_diffusivity_m2_s: float):
        self.model=model
        self.deff=float(effective_diffusivity_m2_s)
        if not np.isfinite(self.deff) or self.deff<=0:
            raise ValueError('pellet_effective_diffusivity_m2_s must be finite and >0')
        self.radius=0.5*float(model.inputs.geometry.particle_diameter_m)
        if not np.isfinite(self.radius) or self.radius<=0:
            raise ValueError('Particle radius must be finite and positive')
        self.names=tuple(model.species_order)
        self.nu=np.asarray(model.stoichiometric_vector,dtype=float)
        for needed in ('CO2','H2','CH4','H2O'):
            if needed not in self.names:raise ValueError('Pellet surrogate expects methanation species')

    def intrinsic_rate(self, c: np.ndarray, t_s: float, pressure: float) -> float:
        c=np.maximum(np.asarray(c,dtype=float),0.0)
        total=float(np.sum(c))
        if total<=0:return 0.0
        fractions={name:float(value/total) for name,value in zip(self.names,c)}
        state=MixtureState(pressure_Pa=float(pressure),temperature_K=float(max(t_s,250.0)),mole_fractions=fractions)
        return float(self.model.kinetics.rate(state).net_rate_mol_per_m3_s)

    def correction(self, c: np.ndarray, intrinsic_rate: float) -> tuple[float,float]:
        """Return (eta,phi).  Forward: min(C_CO2,C_H2/4), reverse: min(C_CH4,C_H2O/2).

        This limiting-reactant concentration is a surrogate first-order scale,
        NOT the differential kinetic order of the original methanation law.
        """
        if not np.isfinite(intrinsic_rate):raise ValueError('Nonfinite intrinsic rate')
        if abs(intrinsic_rate)<1e-25:return 1.0,0.0
        safe=np.maximum(np.asarray(c,dtype=float),0.0)
        values={name:float(value) for name,value in zip(self.names,safe)}
        if intrinsic_rate>=0:
            ref=min(values['CO2'],values['H2']/4.0)
        else:
            ref=min(values['CH4'],values['H2O']/2.0)
        if ref<=1e-14:
            # Avoid spuriously extending fractional-order kinetics to a zero-supply pellet.
            return 0.0,float('inf')
        # k_app is based on the *net rate*, not a true kinetic derivative.
        phi=self.radius*np.sqrt(abs(intrinsic_rate)/(ref*self.deff))
        return spherical_effectiveness(phi),float(phi)

    def effective_rate(self,c:np.ndarray,t_s:float,pressure:float)->float:
        rate=self.intrinsic_rate(c,t_s,pressure)
        eta,_=self.correction(c,rate)
        return float(rate*eta)

    def evaluate(self,c:np.ndarray,t_s:np.ndarray,p_by_z:np.ndarray)->PelletResult:
        c=np.asarray(c,dtype=float);t_s=np.asarray(t_s,dtype=float);p=np.asarray(p_by_z,dtype=float)
        ns,nz,nr=c.shape
        if ns!=len(self.names) or t_s.shape!=(nz,nr) or p.shape!=(nz,):
            raise ValueError('Pellet fields have inconsistent shapes')
        if not (np.isfinite(c).all() and np.isfinite(t_s).all() and np.isfinite(p).all()):
            raise ValueError('Pellet fields must be finite')
        intrinsic=np.empty((nz,nr));eta=np.empty_like(intrinsic);phi=np.empty_like(intrinsic)
        for z in range(nz):
            for j in range(nr):
                intrinsic[z,j]=self.intrinsic_rate(c[:,z,j],t_s[z,j],p[z])
                eta[z,j],phi[z,j]=self.correction(c[:,z,j],intrinsic[z,j])
        return PelletResult(intrinsic*eta,intrinsic,eta,phi)


__all__=['PelletResult','SphericalPelletEffectiveness','spherical_effectiveness']
