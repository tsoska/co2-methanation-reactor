"""Coupled conservative species balance + EOS/Ergun algebraic closure.

The *pressure variable is not integrated separately*: p=R*T*sum(C_i).
Momentum is quasi-steady Ergun at all axial FVM faces, with fixed reservoir
inlet/outlet pressures, and a uniform-in-r superficial axial face velocity.
This closes the storage-continuity system through the species balances.
"""
from __future__ import annotations
import numpy as np
from scipy.sparse import lil_matrix
from ._rhs import TransientSpatialRHS
from ._flow import ErgunEOSFlow
from ._state import pack_state, unpack_state
from .....chemistry import RGAS


class ErgunEOSSpatialRHS(TransientSpatialRHS):
    def __init__(self, model, *, reaction_enabled=True, outlet_pressure_Pa=None):
        super().__init__(model,reaction_enabled=reaction_enabled)
        self.flow = ErgunEOSFlow(model,self.nz,self.nr,
                                 self.radial_denominator,outlet_pressure_Pa)
        self.last_flow_snapshot = None

    def initial_fields(self):
        return self.flow.initial_fields(self.nz,self.nr)

    def _convective_flux(self,c,u):
        """(Ns,Nz+1,Nr), mol/(m2 s); upwind for both flow directions."""
        face=np.empty((self.ns,self.nz+1,self.nr))
        c_in=self.active_inlet_concentrations_mol_m3[:,None]
        if self.flow.inlet_flow_mode == 'fixed_molar_flow':
            # Prescribed TOTAL incoming species flux; with no additional inlet
            # diffusive flux this is a Danckwerts-like conservative BC. Inlet
            # pressure and u[0] are solved consistently by the Ergun half-cell.
            face[:,0,:] = self.flow.target_molar_flux_mol_m2_s * self.flow.xin[:,None]
        else:
            face[:,0,:]=np.maximum(u[0],0.0)*c_in+np.minimum(u[0],0.0)*c[:,0,:]
        face[:,1:-1,:]=(np.maximum(u[None,1:-1,None],0.0)*c[:,:-1,:]
                         +np.minimum(u[None,1:-1,None],0.0)*c[:,1:,:])
        # Reverse-flow boundary uses initial reservoir composition at P_out.
        c_out=self.flow.xin*self.flow.pout/(RGAS*self.flow.temperature_in)
        face[:,-1,:]=(np.maximum(u[-1],0.0)*c[:,-1,:]
                      +np.minimum(u[-1],0.0)*c_out[:,None])
        return face

    def __call__(self,t,y):
        c,temp=unpack_state(y,self.ns,self.nz,self.nr)
        snap=self.flow.snapshot(c,temp)
        self.last_flow_snapshot=snap
        vel=snap.face_velocity_m_s
        flux=self._convective_flux(c,vel)
        species_rhs=(flux[:,:-1,:]-flux[:,1:,:])/self.dz
        species_rhs+=self._axial_divergence(c,self.active_inlet_concentrations_mol_m3,
                                            0.0,self.eps*self.dax)
        species_rhs+=self._radial_divergence(c,self.eps*self.dr_species)
        sources,heat=self.reaction_sources(c,temp,snap.axial_pressure_Pa)
        species_rhs+=sources
        # Approximate sensible-temperature equation: convective temperature
        # *gradient*, not divergence of u*T. This retains an isothermal state
        # under variable gas flow, while pressure-work is still neglected.
        u_cells=0.5*(vel[:-1]+vel[1:])
        temp_left=np.vstack((np.full((1,self.nr),self.frozen.inlet_temperature_K),temp[:-1]))
        temp_right=np.vstack((temp[1:],np.full((1,self.nr),self.frozen.inlet_temperature_K)))
        upstream=np.where(u_cells[:,None]>=0,temp_left,temp_right)
        advective_heat=-self.frozen.gas_rho_cp_J_m3_K*u_cells[:,None]*(temp-upstream)/self.dz
        energy_rhs=(advective_heat
                    +self._axial_divergence(temp,np.asarray(self.frozen.inlet_temperature_K),
                                              0.0,self.lax)
                    +self._radial_divergence(temp,self.lr))
        energy_rhs[:,-1]+=(self.wall_h_eff*self.wall_av*(self.twall-temp[:,-1]))
        energy_rhs+=heat
        return pack_state(species_rhs/self.eps,
                          energy_rhs/self.frozen.bed_rho_cp_J_m3_K)

    def jac_sparsity(self):
        # Axial pressure p(z) depends on every radial cell's C_i and T.
        # Each residual row therefore couples to all variables in z-1,z,z+1.
        nvar=self.ns+1
        block=self.nz*self.nr
        N=nvar*block
        s=lil_matrix((N,N),dtype=np.int8)
        for z in range(self.nz):
            source=[]
            for zz in range(max(0, z - 2), min(self.nz, z + 3)):
                for k in range(self.nr):
                    for a in range(nvar):
                        source.append(a*block+zz*self.nr+k)
            for k in range(self.nr):
                for a in range(nvar):
                    row=a*block+z*self.nr+k
                    s[row,source]=1
                    if k>0:s[row,a*block+z*self.nr+k-1]=1
                    if k<self.nr-1:s[row,a*block+z*self.nr+k+1]=1
        return s.tocsr()


__all__=['ErgunEOSSpatialRHS']
