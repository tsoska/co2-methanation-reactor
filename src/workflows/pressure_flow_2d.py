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

class LocalTransportMixin:
    def jac_sparsity(self):
        # Local vector drag uses the axial/radial neighbours and diagonals
        # needed to reconstruct transverse gradients. No global radial coupling.
        from scipy.sparse import lil_matrix
        block=self.nz*self.nr;nvar=self.ns+1
        mask=lil_matrix((nvar*block,nvar*block),dtype=np.int8)
        for z in range(self.nz):
            for r in range(self.nr):
                columns=[a*block+zz*self.nr+rr
                    for a in range(nvar)
                    for zz in range(max(0,z-1),min(self.nz,z+2))
                    for rr in range(max(0,r-1),min(self.nr,r+2))]
                for a in range(nvar):mask[a*block+z*self.nr+r,columns]=1
        return mask.tocsr()

    def thermo(self,temperature):
        temp=np.asarray(temperature)
        vals=np.where(temp.real>=250,temp,250).reshape(-1)
        h=np.empty((self.ns,vals.size),dtype=vals.dtype);cp=np.empty_like(h)
        for i,sp in enumerate(self._species):
            h[i]=RGAS*vals*sp.nasa.h_RT(vals)
            cp[i]=RGAS*sp.nasa.cp_R(vals)
        return h.reshape((self.ns,)+temp.shape),cp.reshape((self.ns,)+temp.shape)

    def __call__(self,time,y):
        state=np.asarray(y).reshape(self.ns+1,self.nz,self.nr)
        dc,dt=self.terms(state[:self.ns],state[self.ns])
        return np.concatenate((dc.ravel(),dt.ravel()))

    def _reaction_rhs(self,y):
        state=y.reshape(self.ns+1,self.nz,self.nr);c,t=state[:self.ns],state[self.ns]
        source,_=self.reaction_sources(c,t)
        dc=source/self.eps
        h,cp=self.thermo(t)
        cv=self.solid_storage(t)+self.eps*np.sum(np.maximum(c,0)*(cp-RGAS),axis=0)
        dt=-np.sum((h-RGAS*t)*source,axis=0)/cv
        return np.concatenate((dc.ravel(),dt.ravel()))

    def jacobian(self,time,y):
        # Complex-step for stiff transport: no subtraction of nearly equal
        # pressure-derived residuals. Branches retain their real-state choice.
        # The nonlinear pellet closure stays real and uses local centred FD.
        from scipy.sparse import csc_matrix
        if not hasattr(self,'_jac_pattern'):
            self._jac_pattern=self.jac_sparsity().tocsc()
            self._jac_groups=[]
            for a in range(self.ns+1):
                for zi in range(3):
                    for ri in range(3):
                        ids=[a*self.nz*self.nr+z*self.nr+r
                             for z in range(zi,self.nz,3) for r in range(ri,self.nr,3)]
                        if ids:self._jac_groups.append(np.asarray(ids))
        pattern=self._jac_pattern;values=np.empty_like(pattern.data,dtype=float)
        reaction=self.reaction_enabled
        self.reaction_enabled=False
        try:
            for ids in self._jac_groups:
                pert=y.astype(complex);pert[ids]+=1e-25j
                deriv=self(time,pert).imag/1e-25
                for col in ids:
                    lo,hi=pattern.indptr[col:col+2]
                    values[lo:hi]=deriv[pattern.indices[lo:hi]]
        finally:
            self.reaction_enabled=reaction
        jac=csc_matrix((values,pattern.indices,pattern.indptr),shape=pattern.shape)
        if reaction:
            from scipy.sparse import coo_matrix
            block=self.nz*self.nr;rows=[];cols=[];data=[]
            for a in range(self.ns+1):
                ids=np.arange(a*block,(a+1)*block)
                step=1e-5*np.maximum(abs(y[ids]),1.)
                plus=y.copy();minus=y.copy();plus[ids]+=step;minus[ids]-=step
                if a<self.ns:minus[ids]=np.maximum(minus[ids],0)
                diff=(self._reaction_rhs(plus)-self._reaction_rhs(minus)).reshape(self.ns+1,block)
                diff/=plus[ids]-minus[ids]
                for b in range(self.ns+1):
                    rows.extend(np.arange(b*block,(b+1)*block));cols.extend(ids);data.extend(diff[b])
            jac=jac+coo_matrix((data,(rows,cols)),shape=jac.shape).tocsc()
        return jac

    def _convective_flux(self,c,u):
        face=np.empty((self.ns,self.nz+1,self.nr),dtype=c.dtype)
        face[:,0]=self.flow.target_molar_flux_mol_m2_s*self.flow.xin[:,None]
        face[:,1:-1]=u[None,1:-1]*np.where(u[None,1:-1].real>=0,c[:,:-1],c[:,1:])
        cout=self.flow.xin*self.flow.pout/(RGAS*self.flow.temperature_in)
        face[:,-1]=u[-1]*np.where(u[-1].real>=0,c[:,-1],cout[:,None])
        return face

    def _transport_fluxes(self,c,vel):
        adv=self._convective_flux(c,vel);dax=np.zeros_like(adv)
        dax[:,1:-1]=self.eps*self._axial_dispersion_faces(vel)*(c[:,:-1]-c[:,1:])/self.dz
        ur=self.last_flow_snapshot.radial_face_velocity_m_s
        rad_adv=np.zeros((self.ns,self.nz,self.nr+1),dtype=c.dtype)
        rad_adv[:,:,1:-1]=ur[None,:,1:-1]*np.where(ur[None,:,1:-1].real>=0,c[:,:,:-1],c[:,:,1:])
        f=(self.r_edges[1:-1]-self.r[:-1])/self.radial_center_distances
        rad_diff=np.zeros_like(rad_adv)
        rad_diff[:,:,1:-1]=self.eps*self.dr_species*((1-f)*self.flow.d_ratio[:,:-1]+f*self.flow.d_ratio[:,1:])*(c[:,:,:-1]-c[:,:,1:])/self.radial_center_distances
        self.radial_advective_flux=rad_adv;self.radial_diffusive_flux=rad_diff
        return adv,dax,rad_adv+rad_diff

    def _temperature_faces(self,t,vel):
        ta=np.empty((self.nz+1,self.nr),dtype=t.dtype)
        ta[0]=self.frozen.inlet_temperature_K
        ta[1:-1]=np.where(vel[1:-1].real>=0,t[:-1],t[1:])
        ta[-1]=np.where(vel[-1].real>=0,t[-1],self.frozen.inlet_temperature_K)
        td=np.empty_like(ta);td[0]=.5*(self.frozen.inlet_temperature_K+t[0])
        td[1:-1]=.5*(t[:-1]+t[1:]);td[-1]=t[-1]
        tr=np.empty((self.nz,self.nr+1),dtype=t.dtype);tr[:,0]=t[:,0];tr[:,-1]=t[:,-1]
        f=(self.r_edges[1:-1]-self.r[:-1])/self.radial_center_distances
        tr[:,1:-1]=(1-f)*t[:,:-1]+f*t[:,1:]
        return ta,td,tr

    def terms(self, c, t):
        """Compute conservative species RHS, internal-energy flux RHS, local thermo.

        Returned energy_rhs = dU/dt [W/m3] from boundary enthalpy transport,
        thermal conduction, and wall heat exchange. Reaction enthalpy is
        already implicit in dU/dt and species sources.
        """
        snap=self.flow.snapshot(c,t)
        self.last_flow_snapshot=snap
        adv,dax,rad=self._transport_fluxes(c,snap.face_velocity_m_s)
        spec_flux_z=adv+dax
        dc_cons=self._divergence(spec_flux_z,rad)
        sources,_=self.reaction_sources(c,t,snap.axial_pressure_Pa)
        dc_dt=(dc_cons+sources)/self.eps

        tadv,tdiff,trad=self._temperature_faces(t,snap.face_velocity_m_s)
        hadv,_=self.thermo(tadv)
        hdiff,_=self.thermo(tdiff)
        hrad,_=self.thermo(trad)
        hflux_z=np.sum(hadv*adv+hdiff*dax,axis=0)
        ur=snap.radial_face_velocity_m_s
        t_up=trad.copy()
        t_up[:,1:-1]=np.where(ur[:,1:-1].real>=0,t[:,:-1],t[:,1:])
        h_up,_=self.thermo(t_up)
        hflux_r=np.sum(h_up*self.radial_advective_flux+hrad*self.radial_diffusive_flux,axis=0)

        # Positive axial flux points downstream, positive radial points outward.
        h,cp=self.thermo(t)
        stagnant, dispersive = self.axial_conductivities(c, cp, snap.face_velocity_m_s)
        k_ax = stagnant + dispersive
        qcond_z=np.zeros_like(hflux_z)
        if self.flow.inlet_flow_mode != 'fixed_molar_flow':
            qcond_z[0]=2*k_ax[0]*(self.frozen.inlet_temperature_K-t[0])/self.dz
        qcond_z[1:-1]=(.5*(k_ax[:-1]+k_ax[1:]))*(t[:-1]-t[1:])/self.dz
        f=(self.r_edges[1:-1]-self.r[:-1])/self.radial_center_distances
        qcond_r=np.zeros_like(hflux_r)
        qcond_r[:,1:-1]=self.lr*((1-f)*self.flow.k_ratio[:,:-1]+f*self.flow.k_ratio[:,1:])*(t[:,:-1]-t[:,1:])/self.radial_center_distances

        qwall=np.zeros_like(t)
        qwall[:,-1]=(self.hwall / (1+self.hwall*self.wall_center_distance/(self.lr*self.flow.k_ratio[:,-1])))*self.wall_av*(self.twall-t[:,-1])
        energy_rhs=self._divergence(hflux_z+qcond_z,hflux_r+qcond_r)+qwall
        u=h-RGAS*t[None,:,:]
        heat_capacity=self.solid_storage(t)+self.eps*np.sum(np.maximum(c,0.0)*(cp-RGAS),axis=0)
        if np.any(heat_capacity<=0):
            raise ValueError('Nonpositive volumetric heat capacity in energy RHS')
        dt_dt=(energy_rhs-self.eps*np.sum(u*dc_dt,axis=0))/heat_capacity
        self.last_energy_terms=dict(energy_rhs=energy_rhs.copy(),
                                    species_rhs=dc_dt.copy(),
                                    wall_W_m3=qwall.copy(),
                                    solid_and_gas_cv=heat_capacity.copy())
        return dc_dt,dt_dt

