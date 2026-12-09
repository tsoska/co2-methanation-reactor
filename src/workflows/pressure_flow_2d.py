"""Conservative local-pressure flow correction for the 2D workflow.

Axial and radial faces use isotropic quasi-steady Darcy-Forchheimer/Ergun:
 -grad(p) = (a + b*rho*|u|)*u.
Transverse pressure gradients are reconstructed at each face. This is a
porous-medium momentum approximation, not Navier-Stokes. Viscous drag uses the local gas mixture. Uniform imposed inlet molar flux; impermeable
axis/wall; fixed outlet reservoir pressure. Local EOS supplies cell pressure.
"""
from types import SimpleNamespace
import numpy as np
from src.chemistry import RGAS
from src.models.reactor_2d.solvers.transient._flow import ErgunEOSFlow

class LocalPressureFlow(ErgunEOSFlow):
    def __init__(self,model,op):
        super().__init__(model,op.nz,op.nr,op.radial_denominator,
                         model.inputs.grid.transient_mol.outlet_pressure_Pa)
        self.radial_distances=op.radial_center_distances
        self.radial_fraction=(op.r_edges[1:-1]-op.r[:-1])/self.radial_distances

    def snapshot(self,c,t):
        ce=np.where(c.real>=0,c,0);te=np.where(t.real>=250,t,250)
        q=getattr(self,'pressure_offset',None)
        p=RGAS*te*np.maximum(ce.sum(axis=0),1e-12) if q is None else self.pout+q
        if q is None:q=p-self.pout
        rho=np.maximum(np.sum(ce*self.masses[:,None,None],axis=0),1e-10)
        uz=np.zeros((self.nz+1,self.nr),dtype=np.result_type(c,t));ur=np.zeros((self.nz,self.nr+1),dtype=np.result_type(c,t))
        gz=np.zeros_like(uz);gr=np.zeros_like(ur)
        gz[1:-1]=(q[:-1]-q[1:])/self.dz
        gz[-1]=q[-1]/(.5*self.dz)
        gr[:,1:-1]=(q[:,:-1]-q[:,1:])/self.radial_distances
        # Cell transverse gradients, then interpolation to opposite faces.
        # On stretched radial meshes interpolate at the actual face radius.
        gr_cell=.5*(gr[:,:-1]+gr[:,1:])
        gz[0]=gz[1]  # reconstruction only; inlet velocity is prescribed below
        gz_cell=.5*(gz[:-1]+gz[1:])
        gr_on_z=np.zeros_like(gz)
        gr_on_z[1:-1]=.5*(gr_cell[:-1]+gr_cell[1:])
        gr_on_z[-1]=.5*gr_cell[-1]  # reservoir pressure has zero radial gradient
        gz_on_r=np.zeros_like(gr)
        f=self.radial_fraction
        gz_on_r[:,1:-1]=(1-f)*gz_cell[:,:-1]+f*gz_cell[:,1:]
        mu_ratio, self.k_ratio, self.d_ratio = self.transport.ratios(ce, te)
        drag = self.a * mu_ratio
        def component(g, transverse, density, a):
            magnitude=np.sqrt(g*g+transverse*transverse)
            return 2*g/(a+np.sqrt(a**2+4*self.b0*density*magnitude))
        uz[1:-1]=component(gz[1:-1],gr_on_z[1:-1],.5*(rho[:-1]+rho[1:]), .5*(drag[:-1]+drag[1:]))
        uz[-1]=component(gz[-1],gr_on_z[-1],rho[-1],drag[-1])
        ur[:,1:-1]=component(gr[:,1:-1],gz_on_r[:,1:-1],
            (1-f)*rho[:,:-1]+f*rho[:,1:], (1-f)*drag[:,:-1]+f*drag[:,1:])
        # Solve each inlet half-cell with identical prescribed molar flux.
        # f(pin)=pin-pcell-A/pin-B/pin**2; unique positive root above pcell.
        f_rt=self.target_molar_flux_mol_m2_s*RGAS*self.temperature_in
        A=.5*self.dz*(.5*(self.a+drag[0])*f_rt+.5*self.b0*self.molar_mass_in/(RGAS*self.temperature_in)*f_rt**2)
        B=.25*self.dz*self.b0*rho[0]*f_rt**2
        increment=np.zeros_like(p[0])
        pin=p[0].copy()
        for _ in range(20):
            residual=increment-A/pin-B/pin**2
            step=residual/(1+A/pin**2+2*B/pin**3)
            increment-=step
            pin=p[0]+increment
            if np.max(abs(step))<1e-8:break
        if np.max(abs(increment-A/pin-B/pin**2))>1e-5:
            raise RuntimeError('Local inlet pressure solve failed')
        uz[0]=f_rt/pin
        pz=p@self.weights
        return SimpleNamespace(axial_pressure_Pa=pz,cell_pressure_Pa=p,
            face_velocity_m_s=uz,radial_face_velocity_m_s=ur,
            inlet_pressure_Pa=float(pin.real@self.weights),inlet_pressure_by_r_Pa=pin,
            radial_pressure_spread_relative=float(np.max(abs(p-pz[:,None])/pz.real[:,None])))
