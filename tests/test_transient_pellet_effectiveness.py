"""spherical first-order pellet Thiele correction; analytical and coupled checks."""
from __future__ import annotations
import unittest
import numpy as np
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._pellet import spherical_effectiveness
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot


def build(*, pellet='spherical_first_order', deff=1e-7, film='none', km=0.002, react=True, tf=0.007):
    cfg=FullChemistry2DConfig.from_flat(
        solver_type='transient_mol',algorithm_mode='normal',Nz=5,Nr=3,
        radial_discretization='fvm',flow_model='ergun_eos',energy_model='two_temperature',
        reaction_enabled=react,gas_solid_heat_transfer_W_m3_K=1e5,
        pellet_model=pellet,pellet_effective_diffusivity_m2_s=deff,
        mass_transfer_model=film,gas_solid_mass_transfer_m_s=km,
        t_start_s=0.,t_end_s=tf,n_time_outputs=4,time_solver_method='BDF',
        time_solver_rtol=2e-6,time_solver_atol=2e-8,time_solver_max_step_s=0.005)
    return FullChemistry2DReactorModel.from_reactor_params(
        MethanationReactorParams(Ftot0=0.2,T_cool=500.0,h_wall=350.0),2.0,0.025,
        config_2d=cfg)

class PelletTests(unittest.TestCase):
    def test_analytic_sphere_effectiveness(self):
        self.assertAlmostEqual(spherical_effectiveness(0.),1.,places=14)
        self.assertAlmostEqual(spherical_effectiveness(1.),3*(1/np.tanh(1)-1),places=14)
        self.assertAlmostEqual(spherical_effectiveness(10.),0.27,delta=1e-6)
        self.assertAlmostEqual(spherical_effectiveness(1e-4),1.-1e-8/15.,delta=1e-13)
        p=np.array([0,1e-4,1,10,100.]); eta=spherical_effectiveness(p)
        self.assertTrue(np.all((eta>0)&(eta<=1)))
        self.assertTrue(np.all(np.diff(eta)<0))

    def test_reject_negative_thiele(self):
        with self.assertRaises(ValueError):spherical_effectiveness(-0.2)
        with self.assertRaises(ValueError):spherical_effectiveness(float('inf'))

    def test_input_validation(self):
        for val in (0.,-1e-9,float('nan')):
            with self.assertRaises(ValueError):TwoTemperatureErgunEOSSpatialRHS(build(deff=val))
        with self.assertRaises(ValueError):TwoTemperatureErgunEOSSpatialRHS(build(pellet='invalid'))
        with self.assertRaises(ValueError):build(pellet='spherical_first_order',film='invalid').solve()
        cfg=FullChemistry2DConfig.from_flat(solver_type='transient_mol',energy_model='legacy',pellet_model='spherical_first_order')
        m=FullChemistry2DReactorModel.from_reactor_params(MethanationReactorParams(),2.,0.025,config_2d=cfg)
        with self.assertRaises(ValueError):m.solve()

    def test_zero_reaction_no_pellet_effect(self):
        op=TwoTemperatureErgunEOSSpatialRHS(build(react=False),reaction_enabled=False)
        c,tg,ts=op.initial_two_temperature_fields()
        p=op.flow.snapshot(c,tg).axial_pressure_Pa
        src,_=op.reaction_sources(c,ts,p)
        self.assertTrue(np.all(src==0))

    def test_reduced_rate_and_large_deff_limit(self):
        m=build();o=TwoTemperatureErgunEOSSpatialRHS(m)
        c,tg,ts=o.initial_two_temperature_fields();p=o.flow.snapshot(c,tg).axial_pressure_Pa
        intrinsic=TwoTemperatureErgunEOSSpatialRHS(build(pellet='none'))
        intrinsic.reaction_sources(c,ts,p)
        baseline=intrinsic.last_rate_mol_m3_s.copy()
        o.reaction_sources(c,ts,p)
        np.testing.assert_array_less(o.last_rate_mol_m3_s,baseline)
        self.assertTrue(np.all(o.last_pellet_result.effectiveness<1.))
        self.assertTrue(np.all(o.last_pellet_result.effectiveness>0.))
        fast=TwoTemperatureErgunEOSSpatialRHS(build(deff=1e3))
        fast.reaction_sources(c,ts,p)
        np.testing.assert_allclose(fast.last_rate_mol_m3_s,baseline,rtol=1e-8)

    def test_pellet_film_coupling_has_two_resistances(self):
        o=TwoTemperatureErgunEOSSpatialRHS(build(film='film'))
        c,tg,ts=o.initial_two_temperature_fields();p=o.flow.snapshot(c,tg).axial_pressure_Pa
        src,_=o.reaction_sources(c,ts,p)
        self.assertIsNotNone(o.last_film_result)
        self.assertIsNotNone(o.last_pellet_result)
        np.testing.assert_allclose(o.last_rate_mol_m3_s,
            o.last_pellet_result.effective_rate_mol_m3cat_s,rtol=5e-8)
        nu=np.asarray(o.model.stoichiometric_vector)
        np.testing.assert_allclose(src,(1-o.eps)*nu[:,None,None]*o.last_rate_mol_m3_s[None,:,:],rtol=1e-14,atol=1e-13)
        self.assertTrue(np.all(o.last_film_result.surface_concentrations_mol_m3>=0))
        self.assertTrue(np.all(o.last_film_result.surface_concentrations_mol_m3[0]<c[0]))
        np.testing.assert_allclose(o.last_film_result.surface_concentrations_mol_m3.sum(axis=0),c.sum(axis=0),atol=1e-10)

    def test_pellet_can_limit_reverse_reaction(self):
        o=TwoTemperatureErgunEOSSpatialRHS(build(film='none'))
        c,tg,ts=o.initial_two_temperature_fields();c[:]=0;c[2]=220;c[3]=600
        p=o.flow.snapshot(c,tg).axial_pressure_Pa
        o.reaction_sources(c,ts,p)
        self.assertTrue(np.all(o.last_rate_mol_m3_s<0))
        self.assertTrue(np.all(o.last_pellet_result.effectiveness<=1.))

    def test_mass_energy_conservation(self):
        o=TwoTemperatureErgunEOSSpatialRHS(build(film='film'))
        c,tg,ts=o.initial_two_temperature_fields()
        c[0]*=np.linspace(1.,0.8,o.nz)[:,None]
        tg=tg+np.linspace(0.,6.,o.nz)[:,None]
        ts=ts+np.linspace(0.,4.,o.nr)[None,:]
        a=audit_two_temperature_snapshot(o,c,tg,ts)
        self.assertLess(float(np.max(np.abs(a.species_balance_rate_error_mol_s))),1e-10)
        self.assertLess(abs(a.total_energy_balance_rate_error_W),1e-8)

    def test_solver_exports_thiele_effectiveness(self):
        result=build(film='film').solve()
        self.assertEqual(result.final_pellet_effectiveness_factor.shape,(5,3))
        self.assertEqual(result.final_pellet_thiele_modulus.shape,(5,3))
        self.assertTrue(np.isfinite(result.final_pellet_effectiveness_factor).all())
        self.assertIsNotNone(result.final_surface_concentration_mol_m3)
        self.assertTrue(np.all(result.final_pellet_effectiveness_factor<=1.))
        self.assertTrue(np.all(result.final_pellet_effectiveness_factor>0.))
        result_off=build(pellet='none').solve()
        self.assertIsNone(result_off.final_pellet_effectiveness_factor)

if __name__=='__main__':unittest.main()
