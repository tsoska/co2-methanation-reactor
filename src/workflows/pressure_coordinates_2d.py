"""Equivalent pressure coordinates for the conservative concentration ODE.

Replace H2 concentration by q=p-p_out, retaining other concentrations and T.
C_H2=(p_out+q)/(RT)-sum(other C). Chain rule supplies dq/dt, so this is not
an algebraic projection onto a prescribed pressure. H2 balance is retained.
"""
import numpy as np
from src.chemistry import RGAS
from src.workflows.pressure_flow_2d import LocalTransportMixin

class PressureCoordinates(LocalTransportMixin):
    def __init__(self,op):
        self.op=op
        self.pressure_index=op.model.species_order.index('H2')
        self.ns,self.nz,self.nr=op.ns,op.nz,op.nr

    @property
    def reaction_enabled(self):return self.op.reaction_enabled
    @reaction_enabled.setter
    def reaction_enabled(self,value):self.op.reaction_enabled=value

    def encode(self,c,t):
        state=np.concatenate((c,t[None]),axis=0).copy()
        state[self.pressure_index]=RGAS*t*c.sum(axis=0)-self.op.flow.pout
        return state.ravel()

    def decode(self,y):
        s=np.asarray(y).reshape(self.ns+1,self.nz,self.nr)
        c=s[:self.ns].copy();t=s[self.ns];q=c[self.pressure_index].copy()
        c[self.pressure_index]=0
        c[self.pressure_index]=(self.op.flow.pout+q)/(RGAS*t)-c.sum(axis=0)
        return c,t,q

    def transform(self,dc,dt,t,q):
        dq=RGAS*t*dc.sum(axis=0)+(self.op.flow.pout+q)/t*dt
        ans=np.concatenate((dc,dt[None]),axis=0)
        ans[self.pressure_index]=dq
        return ans.ravel()

    def __call__(self,time,y):
        c,t,q=self.decode(y)
        self.op.flow.pressure_offset=q
        try:dc,dt=self.op.terms(c,t)
        finally:del self.op.flow.pressure_offset
        return self.transform(dc,dt,t,q)

    def _reaction_rhs(self,y):
        c,t,q=self.decode(y)
        f=self.op._reaction_rhs(np.concatenate((c,t[None]),axis=0).ravel())
        f=f.reshape(self.ns+1,self.nz,self.nr)
        return self.transform(f[:self.ns],f[self.ns],t,q)

    def jacobian(self,time,y):
        # Same coloured complex-step transport Jacobian, but q may be negative.
        # Reaction finite differences are evaluated locally in these coordinates.
        from scipy.sparse import csc_matrix,coo_matrix
        if not hasattr(self,'_jac_pattern'):
            self._jac_pattern=self.jac_sparsity().tocsc()
            self._jac_groups=[]
            for a in range(self.ns+1):
                for zi in range(3):
                    for ri in range(3):
                        ids=[a*self.nz*self.nr+z*self.nr+r for z in range(zi,self.nz,3) for r in range(ri,self.nr,3)]
                        if ids:self._jac_groups.append(np.asarray(ids))
        pattern=self._jac_pattern;values=np.empty_like(pattern.data,dtype=float)
        enabled=self.reaction_enabled;self.reaction_enabled=False
        try:
            for ids in self._jac_groups:
                pert=y.astype(complex);pert[ids]+=1e-25j
                d=self(time,pert).imag/1e-25
                for col in ids:
                    lo,hi=pattern.indptr[col:col+2]
                    values[lo:hi]=d[pattern.indices[lo:hi]]
        finally:self.reaction_enabled=enabled
        jac=csc_matrix((values,pattern.indices,pattern.indptr),shape=pattern.shape)
        if enabled:
            block=self.nz*self.nr;rows=[];cols=[];values=[]
            for a in range(self.ns+1):
                ids=np.arange(a*block,(a+1)*block);h=1e-5*np.maximum(abs(y[ids]),1.)
                yp=y.copy();ym=y.copy();yp[ids]+=h;ym[ids]-=h
                if a<self.ns and a!=self.pressure_index:ym[ids]=np.maximum(ym[ids],0)
                d=(self._reaction_rhs(yp)-self._reaction_rhs(ym)).reshape(self.ns+1,block)/(yp[ids]-ym[ids])
                for b in range(self.ns+1):
                    rows.extend(np.arange(b*block,(b+1)*block));cols.extend(ids);values.extend(d[b])
            jac+=coo_matrix((values,(rows,cols)),shape=jac.shape).tocsc()
        return jac
