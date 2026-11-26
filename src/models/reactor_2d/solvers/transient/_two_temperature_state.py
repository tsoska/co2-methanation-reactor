"""Packed two-temperature MOL state: concentrations, gas T, solid T."""
from __future__ import annotations
import numpy as np


def pack_two_temperature(c, t_g, t_s):
    c=np.asarray(c, dtype=float)
    t_g=np.asarray(t_g,dtype=float)
    t_s=np.asarray(t_s,dtype=float)
    if c.ndim!=3 or t_g.shape!=c.shape[1:] or t_s.shape!=t_g.shape:
        raise ValueError('Expected C (Ns,Nz,Nr), T_g and T_s (Nz,Nr)')
    return np.concatenate((c.ravel(),t_g.ravel(),t_s.ravel()))


def unpack_two_temperature(y, ns, nz, nr):
    y=np.asarray(y,dtype=float)
    block=nz*nr
    if y.ndim!=1 or y.size!=(ns+2)*block:
        raise ValueError('Two-temperature state length mismatch')
    return (y[:ns*block].reshape(ns,nz,nr),
            y[ns*block:(ns+1)*block].reshape(nz,nr),
            y[(ns+1)*block:].reshape(nz,nr))


__all__=['pack_two_temperature','unpack_two_temperature']
