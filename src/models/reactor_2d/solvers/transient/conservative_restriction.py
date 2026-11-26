"""conservative FV restriction between cylindrical reactor meshes.

The source arrays are FV cell averages.  A fine field is integrated over each
coarse control volume using exact intersections of axial intervals and radial
annuli, without cell-centre interpolation or an assumed wall boundary value.
"""
from __future__ import annotations

import numpy as np


def _edges(values, name):
    edges = np.asarray(values, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0)
            or not np.isclose(edges[0], 0., atol=1e-12, rtol=0)):
        raise ValueError(f'{name} must be strictly increasing FV faces starting at zero')
    return edges


def _overlap(a, b):
    """Intervals a_i intersect b_j; both arrays contain interval endpoints."""
    return np.maximum(0., np.minimum(a[1:, None], b[None, 1:])
                      - np.maximum(a[:-1, None], b[None, :-1]))


def conservative_restrict(fine_field, *, fine_z_faces, fine_r_faces,
                          coarse_z_faces, coarse_r_faces):
    """Restrict (..., Nz_f, Nr_f) FV means to the coarse FV control volumes.

    For the radial overlap, the annular integration measure is pi*d(r**2).
    The common factor pi cancels between each numerator and denominator.
    The two meshes may be non-nested, including graded radial coordinates.
    """
    zf = _edges(fine_z_faces, 'fine z')
    rf = _edges(fine_r_faces, 'fine r')
    zc = _edges(coarse_z_faces, 'coarse z')
    rc = _edges(coarse_r_faces, 'coarse r')
    if (not np.isclose(zc[-1], zf[-1], atol=1e-11, rtol=1e-11)
            or not np.isclose(rc[-1], rf[-1], atol=1e-11, rtol=1e-11)):
        raise ValueError('Reactor meshes must cover the same radius and length')

    field = np.asarray(fine_field, dtype=float)
    if (field.ndim < 2 or field.shape[-2:] != (len(zf)-1, len(rf)-1)
            or not np.isfinite(field).all()):
        raise ValueError('fine_field must be finite with trailing axes (Nz_f, Nr_f)')

    wz = _overlap(zc, zf)
    wr = _overlap(rc**2, rf**2)
    coarse_volume_without_pi = np.diff(zc)[:, None] * np.diff(rc**2)[None, :]
    # Einstein summation accommodates single snapshots and matching histories.
    integrated = np.einsum('ik,...kl,jl->...ij', wz, field, wr, optimize=True)
    return integrated / coarse_volume_without_pi


def restricted_field_errors(coarse_field, fine_field, *,
                            coarse_z_faces, coarse_r_faces,
                            fine_z_faces, fine_r_faces):
    """Volume-weighted errors of the coarse FV means and restricted fine means.

    Returns norms of the last (or only) field, plus the maximum of each norm
    over leading dimensions, with an independent global conservation check.
    The infinity norm is on the *coarse control volumes*, not the fine mesh.
    """
    coarse = np.asarray(coarse_field, dtype=float)
    restricted = conservative_restrict(
        fine_field, coarse_z_faces=coarse_z_faces, coarse_r_faces=coarse_r_faces,
        fine_z_faces=fine_z_faces, fine_r_faces=fine_r_faces)
    if (coarse.shape != restricted.shape or not np.isfinite(coarse).all()):
        raise ValueError('coarse_field must be finite and match the restricted shape')
    zc = _edges(coarse_z_faces, 'coarse z')
    rc = _edges(coarse_r_faces, 'coarse r')
    zf = _edges(fine_z_faces, 'fine z')
    rf = _edges(fine_r_faces, 'fine r')
    wc = np.diff(zc)[:, None] * np.diff(rc**2)[None, :]
    wf = np.diff(zf)[:, None] * np.diff(rf**2)[None, :]
    diff = coarse - restricted
    volume = np.sum(wc)
    l1 = np.sum(np.abs(diff) * wc, axis=(-2, -1)) / volume
    l2 = np.sqrt(np.sum(diff**2 * wc, axis=(-2, -1)) / volume)
    linf = np.max(np.abs(diff), axis=(-2, -1))
    # This identity tests the projection itself, not reactor energy conservation.
    fine_integral = np.sum(np.asarray(fine_field) * wf, axis=(-2, -1))
    restricted_integral = np.sum(restricted * wc, axis=(-2, -1))
    defect = np.max(np.abs(restricted_integral - fine_integral))
    return {
        'L1': float(np.max(l1)), 'L2': float(np.max(l2)),
        'Linf': float(np.max(linf)),
        'L1_final': float(np.asarray(l1).reshape(-1)[-1]),
        'L2_final': float(np.asarray(l2).reshape(-1)[-1]),
        'Linf_final': float(np.asarray(linf).reshape(-1)[-1]),
        'projection_integral_defect_without_pi': float(defect),
    }


__all__ = ['conservative_restrict', 'restricted_field_errors']
