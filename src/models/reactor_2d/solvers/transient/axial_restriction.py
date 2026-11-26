"""conservative axial wall-flux projection and FV axial means."""
from __future__ import annotations

import numpy as np


def _validate_edges(edges, name):
    arr = np.asarray(edges, dtype=float)
    if (arr.ndim != 1 or arr.size < 2 or not np.isfinite(arr).all()
            or abs(arr[0]) > 1e-12 or np.any(np.diff(arr) <= 0)):
        raise ValueError(f'{name} must be increasing FV faces starting at zero')
    return arr


def restrict_axial_wall_flux(fine_flux, *, fine_z_faces, coarse_z_faces):
    """Restrict surface FV mean q'' from fine to coarse axial wall segments.

    All surface segments have the same cylindrical circumference 2*pi*R,
    which cancels; the weights are thus axial *overlap lengths*.
    """
    zf = _validate_edges(fine_z_faces, 'fine z')
    zc = _validate_edges(coarse_z_faces, 'coarse z')
    if not np.isclose(zf[-1], zc[-1], rtol=0, atol=1e-10):
        raise ValueError('Axial domains must have the same length')
    q = np.asarray(fine_flux, dtype=float)
    if q.shape != (zf.size-1,) or not np.isfinite(q).all():
        raise ValueError('fine_flux must be finite and have one mean per axial cell')
    overlap = np.maximum(0.,
                         np.minimum(zc[1:, None], zf[None, 1:])
                         - np.maximum(zc[:-1, None], zf[None, :-1]))
    return (overlap @ q) / np.diff(zc)


def axial_wall_flux_errors(coarse_flux, fine_flux, *, coarse_z_faces, fine_z_faces,
                           radius_m):
    """Compare per-segment outward wall-flux means with surface-area weights."""
    zc = _validate_edges(coarse_z_faces, 'coarse z')
    zf = _validate_edges(fine_z_faces, 'fine z')
    qc = np.asarray(coarse_flux, dtype=float)
    qf = np.asarray(fine_flux, dtype=float)
    if (qc.shape != (zc.size-1,) or not np.isfinite(qc).all()
            or not np.isfinite(radius_m) or radius_m <= 0):
        raise ValueError('Invalid coarse wall flux or reactor radius')
    projected = restrict_axial_wall_flux(qf, fine_z_faces=zf, coarse_z_faces=zc)
    dzc = np.diff(zc)
    dzf = np.diff(zf)
    delta = qc - projected
    L = np.sum(dzc)
    q_c = float(2*np.pi*radius_m*np.sum(qc*dzc))
    q_f = float(2*np.pi*radius_m*np.sum(qf*dzf))
    conservation_defect = float(abs(np.sum(projected*dzc)-np.sum(qf*dzf))
                                * 2*np.pi*radius_m)
    return {
        'L1_W_m2': float(np.sum(np.abs(delta)*dzc) / L),
        'L2_W_m2': float(np.sqrt(np.sum(delta**2*dzc) / L)),
        'Linf_W_m2': float(np.max(np.abs(delta))),
        'wall_power_coarse_W': q_c,
        'wall_power_fine_W': q_f,
        'wall_power_absolute_difference_W': abs(q_c-q_f),
        'wall_power_relative_difference': (float(abs(q_c-q_f)/abs(q_f))
                                           if q_f != 0 else None),
        'projection_heat_rate_defect_W': conservation_defect,
    }


def radially_volume_averaged_axial_profile(field, radial_faces):
    """Return physical annulus-weighted radial means at each axial FV cell."""
    r = _validate_edges(radial_faces, 'radial')
    a = np.asarray(field, dtype=float)
    if (a.ndim != 2 or a.shape[1] != r.size-1 or not np.isfinite(a).all()):
        raise ValueError('Expected finite FV field with axes (Nz,Nr)')
    weights = np.diff(r*r)
    return a @ weights / np.sum(weights)


__all__ = ['restrict_axial_wall_flux', 'axial_wall_flux_errors',
           'radially_volume_averaged_axial_profile']
