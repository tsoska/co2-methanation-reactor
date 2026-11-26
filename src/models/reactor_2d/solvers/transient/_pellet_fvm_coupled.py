"""optional quasi-steady, nonlinear pellet-FVM sources for 2D MOL.

Each reactor cell has an independent, *isothermal*, steady spherical pellet BVP.
No additional transient pellet storage or pellet temperature radial unknown is added.
If film is on, a single augmented nonlinear solve enforces both pellet species
balances and gas-film / pellet surface continuity (same reaction extent).
Equal diffusion coefficients and simplified Stefan correction remain assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

from .....chemistry.thermo_nasa import ATM_PA, RGAS

from ._pellet_fvm import SphericalPelletFVM, SphericalPelletFVMResult
from ._pellet_fvm_jacobian import assemble_pellet_jacobian
from ._pellet import SphericalPelletEffectiveness


@dataclass(frozen=True)
class PelletFVMFieldResult:
    rate_mol_m3_catalyst_s: np.ndarray
    surface_concentrations_mol_m3: np.ndarray
    effectiveness: np.ndarray
    solver_nfev: np.ndarray
    max_species_balance_residual_mol_m3_s: float
    max_film_balance_residual_mol_m2_s: float


class CoupledNonlinearPelletFVM:
    """Gas film and spherical pellet solved at consistent surface concentrations."""

    def __init__(self, model, *, diffusivity_m2_s: float,
                 n_radial_cells: int, mass_transfer_m_s: float | None = None,
                 fast_kinetics: bool = True, fast_jacobian: bool = False,
                 warm_start: bool = False):
        self.nu = np.asarray(model.stoichiometric_vector, dtype=float)
        self.fast_jacobian = bool(fast_jacobian)
        self.species_order = tuple(model.species_order)
        self.pellet = SphericalPelletFVM(
            0.5*float(model.inputs.geometry.particle_diameter_m),
            diffusivity_m2_s, self.nu, n_radial_cells, use_local_jacobian=fast_jacobian)
        self.kinetics = SphericalPelletEffectiveness(model,diffusivity_m2_s)
        self.mass_transfer_m_s = None if mass_transfer_m_s is None else float(mass_transfer_m_s)
        self.fast_kinetics = bool(fast_kinetics)
        self.warm_start = bool(warm_start)
        # Initial iterates only; never reuse a source term or a converged rate.
        # The cache belongs to this solver instance and is not thread safe.
        self._warm_history = {}
        self.warm_attempts = 0
        self.warm_fallbacks = 0
        self.total_cell_solves = 0
        self.total_local_nfev = 0
        if self.mass_transfer_m_s is not None and (
                not np.isfinite(self.mass_transfer_m_s) or self.mass_transfer_m_s <= 0):
            raise ValueError('FVM film coefficient must be positive and finite')

    def _rate_function(self, temperature_K: float, pressure_Pa: float):
        """Return a constant-T/P pore-rate callable, avoiding repeated NASA calls.

        The generic kinetic path remains available for all other models and as
        a precise regression baseline via ``fast_kinetics=False``. We cache
        ONLY quantities invariant during an individual pellet nonlinear solve;
        there is no cross-cell or cross-time state-dependent memoization.
        """
        if not self.fast_kinetics:
            return lambda c: self.kinetics.intrinsic_rate(c, temperature_K, pressure_Pa)
        kinetic = self.kinetics.model.kinetics
        config = kinetic.config
        if config.model_name.lower().strip() not in {
            "project_default", "legacy", "arrhenius_power_law"
        }:
            return lambda c: self.kinetics.intrinsic_rate(c, temperature_K, pressure_Pa)

        t = float(temperature_K)
        t_kinetic = float(config.zhang_temperature_override_K) if (config.zhang_temperature_override_K is not None) else t
        k = (config.catalyst_density_kg_per_m3 * config.k0_mol_per_m3_s_atm_order
             * np.exp(-config.activation_energy_J_per_mol/(RGAS*t_kinetic)))
        order = float(config.reaction_order)
        order_h2 = 4.0*order
        order_h2o = 2.0*order
        patm = float(pressure_Pa)/ATM_PA
        eq = kinetic.catalog.equilibrium_constant(t_kinetic, kinetic.stoichiometry)
        reverse_denom = max(eq**order, 1e-30)
        eff = float(config.effectiveness_factor)
        # Match the historical kinetics exactly, including its two-step
        # effectiveness scaling (which is 1.0 for current default cases).
        factor = eff*eff*k
        names = {name: i for i, name in enumerate(self.species_order)}
        ico2, ih2, ich4, ih2o = (names[n] for n in ('CO2','H2','CH4','H2O'))

        def rate(c):
            c = np.maximum(np.asarray(c, dtype=float), 0.)
            total = float(np.sum(c))
            if total <= 0.:
                return 0.
            fac = patm/total
            fwd = (float(c[ico2]*fac)**order)*(float(c[ih2]*fac)**order_h2)
            if config.reversible:
                rev = ((float(c[ich4]*fac)**order)*
                       (float(c[ih2o]*fac)**order_h2o))/reverse_denom
            else:
                rev = 0.
            return float(factor*(fwd-rev))
        return rate

    def _solve_with_film(self, bulk: np.ndarray, rate_fn, *,
                         initial_profile=None, initial_rate=None) -> tuple[SphericalPelletFVMResult, np.ndarray, int, float]:
        """Joint pellet/film nonlinear solve with r_avg as one extra unknown.

        For identical k_m and Stefan correction, the film closure gives
          Cs = Cb + R/(3*k_m) * (nu - y_bulk*sum(nu)) * r_avg.
        The unknown r_avg must equal the actual pore volume-averaged rate.
        """
        pellet = self.pellet
        total = float(bulk.sum())
        ybulk=bulk/total
        slope=pellet.radius/(3.0*self.mass_transfer_m_s) * (
            self.nu - ybulk*self.nu.sum())
        lower,upper=-np.inf,np.inf
        for ci,si in zip(bulk,slope):
            if si > 1e-16:
                lower=max(lower,-ci/si)
            elif si < -1e-16:
                upper=min(upper,-ci/si)
        if not (np.isfinite(lower) and np.isfinite(upper) and upper>lower):
            raise RuntimeError('No finite, nonnegative gas-film surface concentration interval')
        # Fix the dependent component for the entire nonlinear solve; changing
        # its index during iterations would introduce a discontinuity in the RHS.
        pellet._dependent_index=int(np.argmax(bulk))
        pellet._independent_indices=[i for i in range(len(bulk)) if i!=pellet._dependent_index]
        guess_rate = (float(initial_rate) if initial_rate is not None and np.isfinite(initial_rate)
                      else float(rate_fn(bulk)))
        r0=float(np.clip(guess_rate,lower+1e-8*(upper-lower),upper-1e-8*(upper-lower)))
        c0=bulk+slope*r0
        x0=np.tile(c0[pellet._independent_indices],pellet.nr)
        if initial_profile is not None:
            previous = np.asarray(initial_profile,dtype=float)
            if previous.shape != (len(bulk),pellet.nr):
                raise ValueError('Warm pellet profile must have shape (Ns, Np)')
            old_totals = np.sum(previous,axis=0)
            if np.isfinite(previous).all() and np.all(previous>=0) and np.all(old_totals>0):
                trial = previous.T/old_totals[:,None]*total
                independent = np.maximum(trial[:,pellet._independent_indices],0.)
                row_sums = np.sum(independent,axis=1)
                shrink = np.minimum(1.,(1.-1e-10)*total/np.maximum(row_sums,1e-30))
                x0=(independent*shrink[:,None]).ravel()
        start=np.concatenate((x0,[r0]))
        lb=np.concatenate((np.zeros_like(x0),[lower]))
        ub=np.concatenate((np.full_like(x0,total),[upper]))

        def eval_res(x):
            extent=x[-1]
            cs=bulk+slope*extent
            checked=pellet._balance(x[:-1],cs,rate_fn)
            if isinstance(checked,np.ndarray):
                # The dependent species becomes negative during iteration.
                return np.concatenate((checked,[1e4]))
            res,c,rate,flux,allres=checked
            ravg=float(np.dot(rate,pellet.volumes)/np.sum(pellet.volumes))
            return np.concatenate((res,[extent-ravg]))

        jac = (lambda x: assemble_pellet_jacobian(pellet,x[:-1],bulk+slope*x[-1],
                                                  rate_fn,film_slope=slope)) if self.fast_jacobian else "2-point"
        opt=least_squares(eval_res,start,jac=jac,bounds=(lb,ub),max_nfev=150,
                          ftol=1e-10,xtol=1e-10,gtol=1e-10)
        extent=float(opt.x[-1])
        cs=bulk+slope*extent
        checked=pellet._balance(opt.x[:-1],cs,rate_fn)
        if isinstance(checked,np.ndarray):
            raise RuntimeError('Coupled film/pellet solution has a negative pore species')
        _,c,rate,flux,allres=checked
        ravg=float(np.dot(rate,pellet.volumes)/np.sum(pellet.volumes))
        scale=max(1.,float(np.max(np.abs(rate))),pellet.diffusivity*total/pellet.radius**2)
        resid=float(np.max(np.abs(allres)))
        film_expected = self.mass_transfer_m_s*(cs-bulk)+ybulk*np.sum(flux[-1]/pellet.areas[-1])
        film_error = float(np.max(np.abs(flux[-1]/pellet.areas[-1]-film_expected)))
        if (not opt.success or resid/scale>1e-6 or
                abs(extent-ravg)>1e-6*scale or
                np.min(cs)<-1e-9 or np.min(c)<-1e-9 or
                film_error>1e-6*max(1.,abs(ravg)*pellet.radius)):
            raise RuntimeError(f'Coupled film/pellet did not converge: {opt.message}; '
                               f'pellet residual={resid:.3g}; extent defect={extent-ravg:.3g}; '
                               f'film residual={film_error:.3g}')
        rsurf=float(rate_fn(cs))
        eta=float(ravg/rsurf) if abs(rsurf)>1e-16 else float('nan')
        out=SphericalPelletFVMResult(
            r_centers_m=pellet.centers.copy(),r_faces_m=pellet.edges.copy(),
            concentration_mol_m3=c.T.copy(),surface_concentration_mol_m3=cs.copy(),
            rate_mol_m3cat_s=rate.copy(),volume_average_rate_mol_m3cat_s=ravg,
            surface_intrinsic_rate_mol_m3cat_s=rsurf,effectiveness_factor=eta,
            surface_flux_mol_m2_s=flux[-1]/pellet.areas[-1],
            mass_balance_residual_mol_m3_s=resid,
            max_total_concentration_error_mol_m3=float(np.max(np.abs(c.sum(axis=1)-total))),
            nfev=int(opt.nfev))
        return out,cs,int(opt.nfev),film_error

    def evaluate(self, c: np.ndarray, solid_t: np.ndarray,
                 pressure_by_z: np.ndarray) -> PelletFVMFieldResult:
        c=np.asarray(c,dtype=float)
        solid_t=np.asarray(solid_t,dtype=float)
        pressure_by_z=np.asarray(pressure_by_z,dtype=float)
        ns,nz,nr=c.shape
        if ns!=len(self.nu) or solid_t.shape!=(nz,nr) or pressure_by_z.shape!=(nz,):
            raise ValueError('Invalid coupled pellet field shapes')
        rate=np.zeros((nz,nr))
        eta=np.ones((nz,nr))
        surface=np.empty_like(c)
        evaluations=np.zeros((nz,nr),dtype=int)
        max_pellet_residual=0.0
        max_film_residual=0.0
        for iz in range(nz):
            for ir in range(nr):
                bulk=np.maximum(c[:,iz,ir],0.)
                pressure=float(pressure_by_z[iz])
                temp=float(solid_t[iz,ir])
                if bulk.sum() <= 0:
                    surface[:,iz,ir]=bulk
                    continue
                rate_fn=self._rate_function(temp,pressure)
                key=(iz,ir)
                history=self._warm_history.get(key) if self.warm_start else None
                if history is not None:
                    previous_bulk,previous_t,previous_p,previous_profile,previous_rate=history
                    delta=np.max(np.abs(bulk-previous_bulk))/max(float(bulk.sum()),1.)
                    if delta>0.05 or abs(temp-previous_t)>10. or abs(pressure-previous_p)>0.05*max(pressure,1.):
                        history=None
                if history is not None:
                    self.warm_attempts+=1
                def solve_cell(use_history):
                    profile=history[3] if use_history else None
                    if self.mass_transfer_m_s is None:
                        solved=self.pellet.solve(bulk,rate_fn,initial_concentration_mol_m3=profile)
                        return solved,bulk,solved.nfev,0.0
                    return self._solve_with_film(bulk,rate_fn,
                        initial_profile=profile,
                        initial_rate=history[4] if use_history else None)
                try:
                    out,cs,nfev,film_res=solve_cell(history is not None)
                except (RuntimeError,ValueError):
                    if history is None:
                        raise
                    # The cold solve is the original verified path. Warm
                    # guesses must never turn a solvable case into a failure.
                    self.warm_fallbacks+=1
                    out,cs,nfev,film_res=solve_cell(False)
                if self.warm_start:
                    self._warm_history[key]=(bulk.copy(),temp,pressure,
                                             out.concentration_mol_m3.copy(),
                                             out.volume_average_rate_mol_m3cat_s)
                self.total_cell_solves+=1
                self.total_local_nfev+=int(nfev)
                rate[iz,ir]=out.volume_average_rate_mol_m3cat_s
                eta[iz,ir]=out.effectiveness_factor
                surface[:,iz,ir]=cs
                evaluations[iz,ir]=nfev
                max_pellet_residual=max(max_pellet_residual,out.mass_balance_residual_mol_m3_s)
                max_film_residual=max(max_film_residual,film_res)
        return PelletFVMFieldResult(rate,surface,eta,evaluations,
                                    max_pellet_residual,max_film_residual)


__all__=['CoupledNonlinearPelletFVM','PelletFVMFieldResult']
