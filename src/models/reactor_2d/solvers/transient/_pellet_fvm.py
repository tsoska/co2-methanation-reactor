"""Independent quasi-steady, isothermal spherical pellet FVM benchmark (Stage 10).

The unknowns are the first Ns-1 pore-gas concentrations. The final species
(e.g. N2) is reconstructed from constant total gas concentration P/(R*T).
For equal effective diffusivities we use the Fick--Stefan closure

  N_i = -D_eff grad(C_i) + y_i N_tot,
  div N_tot = sum(nu_i) * r(C),  sum(C_i) = P/(R*T).

The total-flux faces follow by shellwise integration of the local reaction
rates, and FVM conserves every species. Fixed surface concentration is a
Dirichlet boundary condition; this solver does NOT couple to the outer gas
film, solve intra-pellet temperature, or solve pore momentum/Maxwell--Stefan.
It is intentionally independent from the reactor MOL and is NOT used by the
reactor solver until a separate verified coupling stage.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy.optimize import least_squares
from ._pellet_fvm_jacobian import assemble_pellet_jacobian


@dataclass(frozen=True)
class SphericalPelletFVMResult:
    r_centers_m: np.ndarray
    r_faces_m: np.ndarray
    concentration_mol_m3: np.ndarray  # shape (Ns, Np)
    surface_concentration_mol_m3: np.ndarray  # shape (Ns,)
    rate_mol_m3cat_s: np.ndarray       # shape (Np,)
    volume_average_rate_mol_m3cat_s: float
    surface_intrinsic_rate_mol_m3cat_s: float
    effectiveness_factor: float
    surface_flux_mol_m2_s: np.ndarray  # species outward from pellet
    mass_balance_residual_mol_m3_s: float
    max_total_concentration_error_mol_m3: float
    nfev: int


class SphericalPelletFVM:
    """Solve an *isothermal*, fixed-surface-composition nonlinear pellet BVP.

    The last component serves as the dependent species (normally inert N2).
    The concentration constraint with equal D_eff models mixture-averaged
    Stefan transport, not independent-Fick diffusion or pore Maxwell--Stefan.
    """

    def __init__(self, radius_m: float, effective_diffusivity_m2_s: float,
                 stoichiometry, n_radial_cells: int = 12, use_local_jacobian: bool = False):
        self.radius = float(radius_m)
        self.diffusivity = float(effective_diffusivity_m2_s)
        self.nu = np.asarray(stoichiometry, dtype=float)
        self.nr = int(n_radial_cells)
        self.use_local_jacobian = bool(use_local_jacobian)
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError('Pellet radius must be positive and finite')
        if not np.isfinite(self.diffusivity) or self.diffusivity <= 0:
            raise ValueError('Effective pore diffusivity must be positive and finite')
        if self.nu.ndim != 1 or len(self.nu) < 2 or not np.isfinite(self.nu).all():
            raise ValueError('Provide a finite stoichiometric vector with >=2 species')
        if self.nr < 2:
            raise ValueError('Use at least two spherical radial cells')
        self.edges = np.linspace(0.0, self.radius, self.nr + 1)
        self.centers = (self.edges[:-1] + self.edges[1:])/2.0
        self.volumes = (4*np.pi/3.0)*np.diff(self.edges**3)
        self.areas = 4*np.pi*self.edges**2

    def _unpack(self, x, total_c):
        independent = np.asarray(x, dtype=float).reshape(self.nr, len(self.nu)-1)
        final = total_c - independent.sum(axis=1)
        full = np.empty((self.nr,len(self.nu)))
        full[:,self._independent_indices] = independent
        full[:,self._dependent_index] = final
        return full

    def _balance(self, x, cs, rate_function):
        total = float(np.sum(cs))
        c = self._unpack(x, total)
        # During nonlinear iterations reject physically inadmissible pore states.
        if np.any(c < 0.0):
            excess = np.minimum(c[:,self._dependent_index],0.0)
            # Penalize invalid states; the final solution is always checked.
            penalty = 1e4*np.abs(excess)/max(total,1e-30)
            return np.tile(penalty[:,None], (1,len(self.nu)-1)).ravel()
        rate = np.array([float(rate_function(cj)) for cj in c])
        if not np.isfinite(rate).all():
            raise ValueError('Nonfinite kinetic rates inside pellet')
        flux_tot = np.zeros(self.nr+1)
        flux_tot[1:] = self.nu.sum()*np.cumsum(rate*self.volumes)
        flux = np.zeros((self.nr+1,len(self.nu)))
        for j in range(1,self.nr+1):
            if j == self.nr:
                left,right = c[-1],cs
                dist = self.radius-self.centers[-1]
            else:
                left,right = c[j-1],c[j]
                dist = self.centers[j]-self.centers[j-1]
            y_face = (left+right)/(2*total)
            flux[j] = -self.diffusivity*self.areas[j]*(right-left)/dist + y_face*flux_tot[j]
        residual = (flux[1:]-flux[:-1])/self.volumes[:,None] - rate[:,None]*self.nu
        return residual[:,self._independent_indices].ravel(),c,rate,flux,residual

    def solve(self, surface_concentration_mol_m3, rate_function: Callable[[np.ndarray],float],
              *, max_nfev: int = 300, initial_concentration_mol_m3=None) -> SphericalPelletFVMResult:
        cs = np.asarray(surface_concentration_mol_m3, dtype=float)
        if cs.shape != (len(self.nu),) or not np.isfinite(cs).all() or np.any(cs < 0) or cs.sum() <= 0:
            raise ValueError('Surface concentrations must be nonnegative, finite, and nonzero')
        if not callable(rate_function):
            raise ValueError('rate_function must be callable')
        # Remove the most abundant species; positive margin keeps the bounded
        # nonlinear iterations away from a negative dependent concentration.
        self._dependent_index=int(np.argmax(cs))
        self._independent_indices=[k for k in range(len(cs)) if k!=self._dependent_index]
        # Uniform surface fields are a sensible initial iterate for weak reactions.
        x0 = np.broadcast_to(cs[self._independent_indices], (self.nr,len(self.nu)-1)).copy().ravel()
        if initial_concentration_mol_m3 is not None:
            previous = np.asarray(initial_concentration_mol_m3, dtype=float)
            if previous.shape != (len(self.nu),self.nr):
                raise ValueError('Initial pellet profile must have shape (Ns, Np)')
            if np.isfinite(previous).all() and np.all(previous >= 0):
                # Only an initial guess is reused: the new nonlinear problem is
                # always solved to its usual residual tolerance. Rescale the
                # prior profile to the *current* total concentration, then
                # ensure a strictly positive dependent component at each shell.
                old_total = np.sum(previous,axis=0)
                if np.all(old_total > 0):
                    trial = (previous.T / old_total[:,None]) * cs.sum()
                    independent = np.maximum(trial[:,self._independent_indices],0.)
                    row_sum = np.sum(independent,axis=1)
                    shrink = np.minimum(1., (1.-1e-10)*cs.sum()/np.maximum(row_sum,1e-30))
                    x0 = (independent*shrink[:,None]).ravel()
        # The bounds apply to independent species; the dependent inert also
        # needs to be >=0, which is verified explicitly at convergence.
        upper = np.full(x0.size,cs.sum())
        def fun(x):
            result = self._balance(x,cs,rate_function)
            return result if isinstance(result,np.ndarray) else result[0]
        jac = (lambda x: assemble_pellet_jacobian(self,x,cs,rate_function)) if self.use_local_jacobian else "2-point"
        solution = least_squares(fun,x0,jac=jac,bounds=(np.zeros_like(x0),upper),
                                 max_nfev=max_nfev,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        checked = self._balance(solution.x,cs,rate_function)
        if isinstance(checked,np.ndarray):
            raise RuntimeError("Intrapellet solve ended with a negative dependent-species concentration")
        residual,c,rate,flux,all_res = checked
        scale = max(1.0,float(np.max(np.abs(rate))),
                    float(self.diffusivity*cs.sum()/self.radius**2))
        rinf = float(np.max(np.abs(all_res)))
        if (not solution.success and rinf/scale>1e-6) or rinf/scale>1e-6 or np.min(c)<-1e-10:
            raise RuntimeError(f'Intrapellet nonlinear FVM not converged: {solution.message}; residual={rinf:.3g}, scale={scale:.3g}')
        rsurface=float(rate_function(cs))
        ravg=float(np.dot(rate,self.volumes)/np.sum(self.volumes))
        eta=float(ravg/rsurface) if abs(rsurface)>1e-16 else float('nan')
        return SphericalPelletFVMResult(
            r_centers_m=self.centers.copy(),r_faces_m=self.edges.copy(),
            concentration_mol_m3=c.T.copy(),surface_concentration_mol_m3=cs.copy(),
            rate_mol_m3cat_s=rate,volume_average_rate_mol_m3cat_s=ravg,
            surface_intrinsic_rate_mol_m3cat_s=rsurface,effectiveness_factor=eta,
            surface_flux_mol_m2_s=flux[-1]/self.areas[-1],
            mass_balance_residual_mol_m3_s=rinf,
            max_total_concentration_error_mol_m3=float(np.max(np.abs(c.sum(axis=1)-cs.sum()))),
            nfev=int(solution.nfev))


__all__=['SphericalPelletFVM','SphericalPelletFVMResult']
