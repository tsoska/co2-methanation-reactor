"""Tests for a continuum LTNE gas/catalyst energy model."""
from __future__ import annotations
import unittest
import numpy as np
from verification.legacy.run_transient_stage6 import build_model
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.solvers.transient._two_temperature_state import pack_two_temperature, unpack_two_temperature
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS


def make_model(*,reaction_enabled=True,hgs=1e5, ts0=None, t_end=0.01):
    cfg=FullChemistry2DConfig.from_flat(
        Nz=5,Nr=3,radial_discretization='fvm',
        algorithm_mode='normal',solver_type='transient_mol',
        flow_model='ergun_eos',energy_model='two_temperature',
        gas_solid_heat_transfer_W_m3_K=hgs,initial_solid_temperature_K=ts0,
        reaction_enabled=reaction_enabled,
        t_start_s=0,t_end_s=t_end,n_time_outputs=5,
        time_solver_method='BDF',time_solver_rtol=1e-6,
        time_solver_atol=1e-8,time_solver_max_step_s=0.005,
    )
    return FullChemistry2DReactorModel.from_reactor_params(
        MethanationReactorParams(Ftot0=0.2,T_cool=500.0,h_wall=350.0),
        2.0,0.025,config_2d=cfg)


class TwoTemperatureTest(unittest.TestCase):
    def test_state_round_trip(self):
        c=np.arange(30.,dtype=float).reshape((2,5,3))
        g=np.full((5,3),550.);s=np.full((5,3),580.)
        got=unpack_two_temperature(pack_two_temperature(c,g,s),2,5,3)
        for a,b in zip(got,(c,g,s)):
            np.testing.assert_array_equal(a,b)

    def test_invalid_heat_transfer(self):
        with self.assertRaises(ValueError):
            TwoTemperatureErgunEOSSpatialRHS(make_model(hgs=-1))

    def test_gas_solid_exchange_signs(self):
        m=make_model(reaction_enabled=False,hgs=5e4)
        op=TwoTemperatureErgunEOSSpatialRHS(m,reaction_enabled=False)
        c,g,s=op.initial_two_temperature_fields()
        s[:]=g+10.
        # Isolate local heat-exchange: no transport or wall, no chemistry.
        op._transport_fluxes=lambda c,u: (np.zeros((op.ns,op.nz+1,op.nr)),
                                            np.zeros((op.ns,op.nz+1,op.nr)),
                                            np.zeros((op.ns,op.nz,op.nr+1)))
        op.lax=op.lr=op.wall_h_eff=0.
        dc,dg,ds=op.terms_two_temperature(c,g,s)
        self.assertTrue(np.all(dg>0.))
        self.assertTrue(np.all(ds<0.))
        np.testing.assert_allclose(dc,0.,atol=1e-14)
        # Gas+solid internal-energy rate exactly zero cellwise.
        _,cp=op.thermo(g)
        cv=op.eps*np.sum(c*(cp-8.31446261815324),axis=0)
        np.testing.assert_allclose(cv*dg+op.solid_rho_cp*ds,0.,atol=1e-8)

    def test_adiabatic_reaction_heat_placed_in_solid_and_energy_conserved(self):
        m=make_model(reaction_enabled=True,hgs=0.)
        op=TwoTemperatureErgunEOSSpatialRHS(m,reaction_enabled=True)
        c,g,s=op.initial_two_temperature_fields()
        op._transport_fluxes=lambda c,u: (np.zeros((op.ns,op.nz+1,op.nr)),
                                            np.zeros((op.ns,op.nz+1,op.nr)),
                                            np.zeros((op.ns,op.nz,op.nr+1)))
        op.lax=op.lr=op.wall_h_eff=0.
        dc,dg,ds=op.terms_two_temperature(c,g,s)
        self.assertGreater(float(np.max(ds)),0.0)
        np.testing.assert_allclose(dg,0.,atol=1e-11)
        u,cp=op.thermo(g)
        u=u-8.31446261815324*g[None,:,:]
        gas_cv=op.eps*np.sum(c*(cp-8.31446261815324),axis=0)
        total=op.eps*np.sum(u*dc,axis=0)+gas_cv*dg+op.solid_rho_cp*ds
        np.testing.assert_allclose(total,0.,atol=1e-8)

    def test_reactive_time_integration(self):
        m=make_model(ts0=550.,t_end=0.01)
        result=m.solve()
        self.assertEqual(result.solid_temperature_K.shape,(5,5,3))
        self.assertEqual(result.temperature_K.shape,(5,5,3))
        self.assertTrue(np.isfinite(result.solid_temperature_K).all())
        self.assertTrue(np.isfinite(result.temperature_K).all())
        self.assertGreater(float(np.max(result.solid_temperature_K[-1])),550.0)
        self.assertEqual(result.energy_model,'two_temperature')
        self.assertTrue(np.isfinite(result.axial_pressure_Pa).all())

    def test_large_exchange_trends_towards_equal_temperature(self):
        m=make_model(reaction_enabled=False,ts0=570.,hgs=1e7,t_end=0.005)
        result=m.solve()
        start_gap=20.0
        end_gap=float(np.max(np.abs(result.solid_temperature_K[-1]-result.temperature_K[-1])))
        self.assertLess(end_gap,start_gap)


if __name__=='__main__':
    unittest.main()

from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot

class TestTwoTempFVConservation(unittest.TestCase):
    def test_full_fvm_species_and_total_energy_rate_closure(self):
        model=make_model(reaction_enabled=True,hgs=1e5)
        op=TwoTemperatureErgunEOSSpatialRHS(model)
        c,tg,ts=op.initial_two_temperature_fields()
        # Excite heterogeneous radial temperature, axial composition and T.
        tg=tg+np.linspace(0.,8.,op.nz)[:,None]
        ts=ts+np.linspace(5.,15.,op.nr)[None,:]
        c=c.copy()
        c[0]*=np.linspace(1.,0.8,op.nz)[:,None]
        b=audit_two_temperature_snapshot(op,c,tg,ts)
        self.assertLess(max(abs(b.species_balance_rate_error_mol_s)),1e-11)
        self.assertLess(abs(b.total_energy_balance_rate_error_W),1e-8)

class TestThermalEquilibriumLimit(unittest.TestCase):
    def test_strong_exchange_approaches_pseudohomogeneous_temperature(self):
        from verification.legacy.run_transient_stage6 import build_model
        baseline=build_model(5,3,t_end=0.05,nout=6).solve()
        two=make_model(reaction_enabled=True,hgs=1e9,ts0=550.,t_end=0.05).solve()
        max_phase_gap=float(np.max(np.abs(two.temperature_K[-1]-two.solid_temperature_K[-1])))
        max_baseline_difference=float(np.max(np.abs(two.temperature_K[-1]-baseline.temperature_K[-1])))
        self.assertLess(max_phase_gap,3e-4)
        self.assertLess(max_baseline_difference,5e-4)
