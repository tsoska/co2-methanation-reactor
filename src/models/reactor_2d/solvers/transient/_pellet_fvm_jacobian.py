"""Jacobian of the spherical pellet finite-volume species residual.

All geometric/transport derivatives are assembled exactly. Derivatives of
local chemistry are evaluated by *local* concentration perturbations only,
maintaining the fixed total concentration constraint. This replaces the
costly finite differences of the *entire* pellet residual at every column.

No cross-time caching. The result is a square dense Jacobian for the small
per-pellet nonlinear systems, suitable for scipy.optimize.least_squares.
"""
from __future__ import annotations

import numpy as np


def _rate_shell_gradient(c, rate_fn, independent_indices, dependent_index):
    """d rate/d C_ind for fixed sum(C); use feasible one-sided diffs near zero."""
    out = np.zeros(len(independent_indices))
    c = np.asarray(c, dtype=float)
    base = float(rate_fn(c))
    for l, si in enumerate(independent_indices):
        # Keep total C fixed by exchanging concentration with dependent species.
        # step comparable to scipy finite differences for concentration arrays.
        step = 1e-7 * max(1., abs(float(c[si])), abs(float(c[dependent_index])))
        positive = min(step, 0.49 * max(0., float(c[dependent_index])))
        negative = min(step, 0.49 * max(0., float(c[si])))
        if positive > 1e-11 and negative > 1e-11:
            delta_plus = np.zeros_like(c)
            delta_plus[si] = positive
            delta_plus[dependent_index] = -positive
            delta_minus = np.zeros_like(c)
            delta_minus[si] = -negative
            delta_minus[dependent_index] = negative
            out[l] = (float(rate_fn(c + delta_plus))-
                      float(rate_fn(c + delta_minus))) / (positive + negative)
        elif positive > 1e-11:
            plus = c.copy()
            plus[si] += positive
            plus[dependent_index] -= positive
            out[l] = (float(rate_fn(plus)) - base) / positive
        elif negative > 1e-11:
            minus = c.copy()
            minus[si] -= negative
            minus[dependent_index] += negative
            out[l] = (base - float(rate_fn(minus))) / negative
        else:
            # This case is not used for positive interior solutions. Returning
            # zero is a safe local numerical approximation at a zero-rate face.
            out[l] = 0.
    return out


def assemble_pellet_jacobian(pellet, x, cs, rate_fn, film_slope=None):
    """Jacobian for independent pore concentrations, plus film extent if set.

    The derivative of the total Stefan flow includes upstream reaction-rate
    gradients. This produces nonlocal lower-triangular couplings in the radial
    direction, not just nearest-neighbor transport terms.
    """
    nr = pellet.nr
    ns = len(pellet.nu)
    ind = pellet._independent_indices
    dep = pellet._dependent_index
    ni = len(ind)
    nvar = nr*ni
    total = float(np.sum(cs))
    x = np.asarray(x, dtype=float).reshape(nr, ni)
    c = pellet._unpack(x.ravel(), total)
    with_film = film_slope is not None
    ncol = nvar + int(with_film)

    # Penalty branch identical to the current residual's dependent-component
    # penalty. Independent components stay >= 0 because of solver bounds.
    if np.any(c < 0.):
        jac = np.zeros((ncol, ncol))
        for j in range(nr):
            if c[j, dep] < 0.:
                jac[j*ni:(j+1)*ni, j*ni:(j+1)*ni] = 1e4/total
        return jac

    rate = np.array([float(rate_fn(ci)) for ci in c])
    grad = np.array([_rate_shell_gradient(ci, rate_fn, ind, dep) for ci in c])
    basis = np.zeros((ns, ni))
    for l, si in enumerate(ind):
        basis[si, l] = 1.
        basis[dep, l] = -1.

    # Total flux through face f depends on reaction in shells < f.
    total_face = np.zeros(nr+1)
    total_face[1:] = pellet.nu.sum()*np.cumsum(rate*pellet.volumes)
    dflux = np.zeros((nr+1, ns, ncol))
    for f in range(1, nr+1):
        left = c[f-1]
        right = cs if f == nr else c[f]
        distance = ((pellet.radius - pellet.centers[-1]) if f == nr
                    else (pellet.centers[f] - pellet.centers[f-1]))
        factor = pellet.diffusivity * pellet.areas[f] / distance
        yface = (left+right)/(2.*total)
        # Cumulative upstream dependence of N_tot on pore reaction.
        dtotal = (pellet.nu.sum() * grad[:f] * pellet.volumes[:f, None]).ravel()
        dflux[f, :, :f*ni] += yface[:,None] * dtotal[None,:]
        # Local derivatives of Fick diffusion and y_face*N_tot.
        local = factor*basis + (total_face[f]/(2.*total))*basis
        dflux[f, :, (f-1)*ni:f*ni] += local
        if f < nr:
            dflux[f, :, f*ni:(f+1)*ni] += -factor*basis + (total_face[f]/(2.*total))*basis
        elif with_film:
            slope = np.asarray(film_slope, dtype=float)
            dflux[f, :, -1] += -factor*slope + (total_face[f]/(2.*total))*slope

    jac_all = (dflux[1:]-dflux[:-1])/pellet.volumes[:,None,None]
    for j in range(nr):
        jac_all[j, :, j*ni:(j+1)*ni] -= pellet.nu[:,None]*grad[j][None,:]
    jac = jac_all[:,ind,:].reshape(nvar, ncol)
    if with_film:
        jac = np.vstack((jac, np.concatenate((
            -(pellet.volumes[:,None]*grad/np.sum(pellet.volumes)).ravel(), [1.]
        ))))
    return jac


__all__ = ['assemble_pellet_jacobian']
