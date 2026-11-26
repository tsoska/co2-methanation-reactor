import unittest
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from src.workflows.pseudohomogeneous_2d import build
from src.models.reactor_2d.solvers.transient._state import pack_state,unpack_state
from src.chemistry import RGAS

ROOT=Path(__file__).resolve().parents[1]
class TestLocalPressureFlow(unittest.TestCase):
    def setup_model(self):
        cfg=json.loads((ROOT/'configs/koschany_2d_smoke.json').read_text())
        cfg['reactor'].update(Nz=4,Nr=4)
        cfg['cooling']['wall_heat_transfer_W_m2_K']=0
        _,model,op=build(cfg);op.reaction_enabled=False
        return op

    def test_pressure_relaxes_without_changing_conserved_state_by_projection(self):
        op=self.setup_model();c,t=op.initial_fields()
        c[:,:,0]*=1.001;c[:,:,-1]*=.999
        snap=op.flow.snapshot(c,t)
        self.assertTrue(np.all(snap.radial_face_velocity_m_s[:,1]>0))
        self.assertTrue(np.all(snap.radial_face_velocity_m_s[:,-2]>0))
        before=snap.radial_pressure_spread_relative
        sol=solve_ivp(op,(0,.002),pack_state(c,t),method='BDF',rtol=1e-8,atol=1e-10,jac_sparsity=op.jac_sparsity())
        self.assertTrue(sol.success,sol.message)
        cf,tf=unpack_state(sol.y[:,-1],op.ns,op.nz,op.nr)
        after=op.flow.snapshot(cf,tf).radial_pressure_spread_relative
        self.assertLess(after,before*.05)

    def test_boundaries_and_nonuniform_energy_balance(self):
        op=self.setup_model();c,t=op.initial_fields()
        t[:]=np.linspace(1000,600,op.nr)
        # Local EOS pressure near 10 bar despite strong T gradients.
        c*=op.frozen.inlet_temperature_K/t[None,:,:]
        c[:,:,0]*=1.0001
        dc,dt=op.terms(c,t);snap=op.last_flow_snapshot
        np.testing.assert_array_equal(snap.radial_face_velocity_m_s[:,[0,-1]],0)
        adv,dax,rad=op._transport_fluxes(c,snap.face_velocity_m_s)
        areas=np.pi*op.radial_denominator;vol=areas*op.dz
        self.assertAlmostEqual(float(np.sum(adv[:,0]*areas)),op.flow.nominal_molar_flow_mol_s,places=13)
        # Species equations conserve each species in this reaction-free case.
        np.testing.assert_allclose(op.eps*np.sum(dc*vol,axis=(1,2)),
            np.sum((adv[:,0]-adv[:,-1])*areas,axis=1),rtol=1e-10,atol=1e-11)
        h,_=op.thermo(t)
        du=op.last_energy_terms['solid_and_gas_cv']*dt+op.eps*np.sum((h-RGAS*t)*dc,axis=0)
        ta,td,_=op._temperature_faces(t,snap.face_velocity_m_s)
        ha,_=op.thermo(ta);hd,_=op.thermo(td)
        hf=np.sum(ha*adv+hd*dax,axis=0)
        self.assertLess(abs(float(np.sum(du*vol)-np.sum(areas*(hf[0]-hf[-1])))),1e-7)
        np.testing.assert_allclose(snap.cell_pressure_Pa,RGAS*t*c.sum(axis=0),rtol=1e-14)

    def test_vector_drag_for_linear_pressure_field(self):
        op=self.setup_model();c,t=op.initial_fields()
        c[:]=c[:,0:1,0:1]
        gz,gr=2000.,3000.
        p=1e6-gz*op.z[:,None]-gr*op.r[None,:]
        t=p/(RGAS*c.sum(axis=0))
        snap=op.flow.snapshot(c,t)
        rho=float(np.sum(c[:,0,0]*op.flow.masses))
        # Fixed composition: the catalogue hard-sphere viscosity scales as sqrt(T).
        drag = op.flow.a * np.sqrt(t / op.flow.temperature_in)
        def factor(a):
            return 2/(a+np.sqrt(a*a+4*op.flow.b0*rho*np.hypot(gz,gr)))
        az = .5*(drag[1,1]+drag[2,1])
        f = op.flow.radial_fraction[1]
        ar = (1-f)*drag[1,1]+f*drag[1,2]
        self.assertAlmostEqual(snap.face_velocity_m_s[2,1],factor(az)*gz,places=10)
        self.assertAlmostEqual(snap.radial_face_velocity_m_s[1,2],factor(ar)*gr,places=10)
        # The inlet half-cell also satisfies its scalar Ergun boundary law.
        pin=snap.inlet_pressure_by_r_Pa;u=snap.face_velocity_m_s[0]
        rin=pin*op.flow.molar_mass_in/(RGAS*op.flow.temperature_in)
        expected=.5*op.dz*(.5*(op.flow.a+drag[0])*u+op.flow.b0*.5*(rin+rho)*u*u)
        np.testing.assert_allclose(pin-p[0],expected,rtol=1e-8,atol=1e-8)

    def test_hybrid_jacobian_directional_derivative(self):
        op=self.setup_model();op.reaction_enabled=True
        c,t=op.initial_fields();c[2]=1.;c[3]=2.;c[4]=.1
        t[:]=650+np.arange(op.nr)
        y=pack_state(c,t)
        v=np.random.default_rng(5).normal(size=len(y));v/=np.linalg.norm(v)
        jv=op.jacobian(0,y)@v
        h=1e-4
        fd=(op(0,y+h*v)-op(0,y-h*v))/(2*h)
        self.assertLess(np.linalg.norm(fd-jv)/np.linalg.norm(jv),1e-6)
        # The complex-step computation must restore the physical reaction flag.
        self.assertTrue(op.reaction_enabled)

    def test_pressure_coordinate_chain_rule_and_jacobian(self):
        from src.workflows.pressure_coordinates_2d import PressureCoordinates
        op=self.setup_model();op.reaction_enabled=True
        c,t=op.initial_fields();c[2]=1.;c[3]=2.;c[4]=.1;t[:]+=np.arange(op.nr)*5
        pc=PressureCoordinates(op);y=pc.encode(c,t)
        c1,t1,q=pc.decode(y)
        np.testing.assert_allclose(c1,c,rtol=1e-12,atol=1e-12)
        f=pc(0,y).reshape(op.ns+1,op.nz,op.nr)
        # Recover the eliminated H2 derivative by the differentiated EOS.
        dctotal=(f[pc.pressure_index]-(op.flow.pout+q)/t1*f[-1])/(RGAS*t1)
        others=f[:op.ns].copy();others[pc.pressure_index]=0
        dh2=dctotal-others.sum(axis=0)
        op.flow.pressure_offset=q
        try:dc,dt=op.terms(c1,t1)
        finally:del op.flow.pressure_offset
        np.testing.assert_allclose(dh2,dc[pc.pressure_index],rtol=1e-10,atol=1e-8)
        v=np.random.default_rng(7).normal(size=len(y));v/=np.linalg.norm(v)
        jv=pc.jacobian(0,y)@v;h=1e-4
        fd=(pc(0,y+h*v)-pc(0,y-h*v))/(2*h)
        self.assertLess(np.linalg.norm(jv-fd)/np.linalg.norm(jv),1e-6)

    def test_jacobian_sparsity_covers_local_flow_coupling(self):
        op=self.setup_model();c,t=op.initial_fields();t[:]+=np.arange(op.nr)*2
        y=pack_state(c,t);base=op(0,y);mask=op.jac_sparsity().toarray().astype(bool)
        # Probe concentrations and temperature, including interior and boundary.
        for j in range(len(y)):
            pert=y.copy();pert[j]+=1e-4
            delta=op(0,pert)-base
            self.assertLess(float(np.max(abs(delta[~mask[:,j]]),initial=0)),1e-8)

if __name__=='__main__':unittest.main()
