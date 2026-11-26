import unittest
from unittest.mock import patch
import numpy as np
from src.workflows.pseudohomogeneous_1d import build
from src.models.reactor_2d.solvers.transient._pellet import spherical_effectiveness
from src.models.reactor_2d.solvers.transient._state import pack_state,unpack_state
from src.chemistry import RGAS

class TestPseudoHomogeneous1D(unittest.TestCase):
    def setUp(self):
        self.cfg,self.model,self.op=build('configs/pseudohomogeneous_1d.json')

    def test_state_has_one_temperature_and_no_pellet_unknowns(self):
        c,t=self.op.initial_fields()
        self.assertEqual(pack_state(c,t).size,6*self.cfg['reactor']['Nz'])
        with patch('src.models.reactor_2d.solvers.transient._pellet_fvm.SphericalPelletFVM',side_effect=AssertionError('Nested pellet forbidden'),create=True):
            self.assertTrue(np.isfinite(self.op(0,pack_state(c,t))).all())

    def test_integral_quadrature_and_diffusion_limits(self):
        from src.models.reactor_2d.solvers.transient._pellet_integral import IntegralThiele
        c,t=self.op.initial_fields()
        a=IntegralThiele(self.model,1e-7,24).evaluate(c,t)
        b=IntegralThiele(self.model,1e-7,64).evaluate(c,t)
        np.testing.assert_allclose(a[0],b[0],rtol=2e-4)
        fast=IntegralThiele(self.model,1e4).evaluate(c,t)
        np.testing.assert_allclose(fast[1],1,atol=1e-8)
        slow=IntegralThiele(self.model,1e-9).evaluate(c,t)
        self.assertTrue(np.all(slow[1]<a[1]))
        self.assertTrue(np.all((a[1]>0)&(a[1]<=1)))
        # Rates must be identical to existing kinetics when eta is removed.
        from src.chemistry import MixtureState
        for z in (0,15,31):
            cc=c[:,z,0]; T=t[z,0]; P=RGAS*T*cc.sum()
            state=MixtureState(P,T,dict(zip(self.model.species_order,cc/cc.sum())))
            self.assertAlmostEqual(a[3][z,0],self.model.kinetics.rate(state).net_rate_mol_per_m3_s,places=10)

    def test_exact_first_order_limit(self):
        from dataclasses import replace
        from src.models.reactor_2d.solvers.transient._pellet_integral import IntegralThiele
        self.model.kinetics.config=replace(self.model.kinetics.config,reaction_order=0.2,reversible=False)
        c,t=self.op.initial_fields();c[:]=0;c[0]=100;c[1]=400
        r,eta,phi,intrinsic=IntegralThiele(self.model,1e-7).evaluate(c,t)
        # With H2=4 CO2 and n=0.2, the irreversible power law is exactly
        # first order along the stoichiometric path.
        local_D = 1e-7*self.op.flow.transport.ratios(c,t)[2]
        exact_phi=self.op.pellet.R*np.sqrt(intrinsic/(100*local_D))
        np.testing.assert_allclose(phi,exact_phi,rtol=1e-12)
        np.testing.assert_allclose(eta,spherical_effectiveness(exact_phi),rtol=1e-12)

    def test_reverse_and_zero_rate(self):
        c,t=self.op.initial_fields();c[:]=0;c[2]=50;c[3]=100;c[4]=2
        r,eta,phi,intrinsic=self.op.pellet.evaluate(c,t)
        self.assertTrue(np.all(r<0));self.assertTrue(np.all((eta>0)&(eta<=1)))
        c[:]=0;c[4]=50
        r,eta,phi,_=self.op.pellet.evaluate(c,t)
        np.testing.assert_array_equal(r,0)

    def test_mass_and_energy_conservation(self):
        c,t=self.op.initial_fields();t[:,0]+=np.linspace(0,20,self.op.nz)
        dc,dt=self.op.terms(c,t);snap=self.op.last_flow_snapshot
        adv,dax,rad=self.op._transport_fluxes(c,snap.face_velocity_m_s)
        area=self.model.inputs.geometry.cross_section_area_m2;vol=area*self.op.dz
        masses=self.op.flow.masses
        storage=self.op.eps*vol*np.sum(dc*masses[:,None,None])
        boundary=area*np.sum(masses*(adv[:,0,0]+dax[:,0,0]-adv[:,-1,0]-dax[:,-1,0]))
        self.assertLess(abs(storage-boundary),1e-10)
        h,_=self.op.thermo(t)
        du=self.op.last_energy_terms['solid_and_gas_cv']*dt+self.op.eps*np.sum((h-RGAS*t)*dc,axis=0)
        ta,td,_=self.op._temperature_faces(t,snap.face_velocity_m_s)
        ha,_=self.op.thermo(ta);hd,_=self.op.thermo(td)
        hf=np.sum(ha*adv+hd*dax,axis=0)
        expected=area*(hf[0,0]-hf[-1,0])+vol*np.sum(self.op.last_energy_terms['wall_W_m3'])
        self.assertLess(abs(vol*np.sum(du)-expected),1e-7)

    def test_wall_is_overall_bulk_coefficient(self):
        self.assertEqual(self.op.wall_h_eff,self.cfg['cooling']['wall_heat_transfer_W_m2_K'])
        self.assertAlmostEqual(self.op.wall_av,4/0.025)

if __name__=='__main__':unittest.main()
