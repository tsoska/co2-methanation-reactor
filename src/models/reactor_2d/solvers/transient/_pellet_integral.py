"""Generalized integral-Thiele approximation; no pellet spatial solve.

Equal, constant species diffusivity and isothermal pores reduce concentrations
along the stoichiometric path C=C_surface+sign(rate)*nu*x. The equilibrium
extent (or reactant exhaustion) bounds a scalar rate integral I. We use
phi_R=R*abs(r_surface)/sqrt(2*D*I) in the spherical first-order expression.
This interpolation matches first-order kinetics exactly and the strong-
diffusion asymptote. It is NOT exact for nonlinear reversible kinetics.
See docs/model.md for derivation and limitations.
"""
import numpy as np
from .....chemistry.local_transport import LocalGasTransport
from .....chemistry import RGAS
from .....chemistry.thermo_nasa import ATM_PA
from ._pellet import spherical_effectiveness


# Classical first-order framework: Thiele (1939), doi:10.1021/ie50355a027.
# The generalized integral modulus is an approximate nonlinear extension.
class IntegralThiele:
    def __init__(self, model, diffusivity, quadrature_points=24, rate_function=None):
        self.rate_function = rate_function
        self.model = model
        self.transport = LocalGasTransport(model)
        self.D = float(diffusivity)
        self.R = model.inputs.geometry.particle_diameter_m / 2
        if self.D <= 0 or not np.isfinite(self.D):
            raise ValueError('Positive finite pellet diffusivity required')
        self.nu = np.asarray(model.stoichiometric_vector)
        self.cfg = model.kinetics.config
        if self.cfg.model_name != 'project_default' or self.cfg.effectiveness_factor != 1:
            raise ValueError('Integral closure supports project_default kinetics with intrinsic eta=1')
        nodes, weights = np.polynomial.legendre.leggauss(quadrature_points)
        self.nodes = (nodes + 1) / 2
        self.weights = weights / 2

    def evaluate(self, concentration, temperature):
        c = np.maximum(np.asarray(concentration, float), 0)
        t = np.maximum(np.asarray(temperature, float), 250)
        shape = t.shape
        c = c.reshape(5, -1); t = t.ravel()
        n = self.cfg.reaction_order
        k = self.cfg.catalyst_density_kg_per_m3 * self.cfg.k0_mol_per_m3_s_atm_order * np.exp(-self.cfg.activation_energy_J_per_mol/(RGAS*t))
        keq = np.array([self.model.catalog.equilibrium_constant(float(T), self.model.kinetics.stoichiometry) for T in t])
        reverse_scale = 1 / np.maximum(keq**n, 1e-30) if self.cfg.reversible else np.zeros_like(t)
        alpha = RGAS*t/ATM_PA
        def rate(values):
            # values (species, quadrature-or-singleton, cell); p_i=C_i RT.
            p = np.maximum(values, 0)*alpha[None,None,:]
            return k[None,:]*(p[0]**n*p[1]**(4*n)-reverse_scale[None,:]*p[2]**n*p[3]**(2*n))
        if self.rate_function is not None:
            def rate(values):
                return self.rate_function(values, t[None,:])
        r = rate(c[:,None,:])[0]
        direction = np.where(r >= 0, 1., -1.)
        path = self.nu[:,None]*direction[None,:]
        xmax = np.min(np.where(path < 0, c/np.maximum(-path, 1e-300), np.inf), axis=0)
        def directed_rate(x):
            return direction[None,:]*rate(c[:,None,:]+path[:,None,:]*x[None,:,:])
        # Monotone scalar equilibrium bracket, not a pellet BVP/nonlinear field solve.
        lo = np.zeros_like(xmax); hi = xmax.copy()
        for _ in range(44):
            mid = (lo+hi)/2
            positive = directed_rate(mid[None,:])[0] > 0
            lo = np.where(positive, mid, lo)
            hi = np.where(positive, hi, mid)
        extent = (lo+hi)/2
        integral = extent * np.sum(self.weights[:,None]*np.maximum(directed_rate(self.nodes[:,None]*extent[None,:]),0),axis=0)
        phi = np.zeros_like(r)
        active = (integral > 1e-280) & (np.abs(r) > 1e-20)
        local_D = self.D * self.transport.ratios(c, t)[2]
        phi[active] = self.R*np.abs(r[active])/np.sqrt(2*local_D[active]*integral[active])
        eta = spherical_effectiveness(phi)
        # No admissible reaction extent: a missing consumed species cannot
        # sustain a pellet flux. Do not turn an empty integral into eta=1.
        eta = np.where((integral <= 1e-280) & (np.abs(r) > 1e-20), 0., eta)
        # At exactly zero net rate eta has no observable meaning; return 1.
        return (r*eta).reshape(shape), eta.reshape(shape), phi.reshape(shape), r.reshape(shape)
