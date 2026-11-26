"""Tests for Stage-4 variable-pressure transient porous-bed closure."""
import unittest
import numpy as np

from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import (
    FullChemistry2DConfig, FullChemistry2DReactorModel,
)
from src.models.reactor_2d.solvers.transient._ergun_rhs import ErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._state import pack_state, unpack_state
from src.chemistry import RGAS


def build_model(**kw):
    d=dict(solver_type="transient_mol",algorithm_mode="normal",flow_model="ergun_eos",
           Nz=8,Nr=3,reaction_enabled=False,t_end_s=.01,n_time_outputs=3)
    d.update(kw)
    cfg=FullChemistry2DConfig.from_flat(**d)
    params=MethanationReactorParams(Ftot0=.2,T_cool=550.,h_wall=0.)
    return FullChemistry2DReactorModel.from_reactor_params(params,2.,.025,config_2d=cfg)


class TestErgunEOSFlow(unittest.TestCase):
    def test_default_inlet_flow_rejected_for_ergun(self):
        cfg=FullChemistry2DConfig.from_flat(solver_type='transient_mol',algorithm_mode='normal',
                                            Nz=4,Nr=3,flow_model='ergun_eos',
                                            reaction_enabled=False)
        model=FullChemistry2DReactorModel.from_reactor_params(
            MethanationReactorParams(Ftot0=2.0),2.,.025,config_2d=cfg)
        with self.assertRaisesRegex(ValueError,'incompatible with positive outlet pressure'):
            model.solve()

    def test_eos_exact_at_all_initial_cells(self):
        op=ErgunEOSSpatialRHS(build_model(),reaction_enabled=False)
        c,t=op.initial_fields()
        snap=op.flow.snapshot(c,t)
        np.testing.assert_allclose(snap.cell_pressure_Pa,RGAS*t*c.sum(axis=0),rtol=1e-13)
        self.assertGreater(snap.axial_pressure_Pa[0],snap.axial_pressure_Pa[-1])
        self.assertLess(op.flow.pout,op.flow.pin)
        self.assertTrue(np.all(np.isfinite(snap.face_velocity_m_s)))
        self.assertTrue(np.all(snap.face_velocity_m_s>0))

    def test_ergun_closure_recovers_local_pressure_gradient(self):
        op=ErgunEOSSpatialRHS(build_model(),reaction_enabled=False)
        c,t=op.initial_fields()
        snap=op.flow.snapshot(c,t)
        p=snap.axial_pressure_Pa
        drop=np.r_[((op.flow.pin-p[0])/(op.dz/2)), (p[:-1]-p[1:])/op.dz,
                   ((p[-1]-op.flow.pout)/(op.dz/2))]
        rho=np.sum(c*op.flow.masses[:,None,None],axis=0)
        rz=np.sum(rho*op.flow.weights[None,:],axis=1)
        rface=np.r_[0.5*(op.flow.rho_in+rz[0]), 0.5*(rz[:-1]+rz[1:]), rz[-1]]
        u=snap.face_velocity_m_s
        np.testing.assert_allclose(op.flow.a*u+op.flow.b0*rface*u*np.abs(u),drop,rtol=1e-12,atol=1e-6)

    def test_fvm_integrated_mass_balance_without_reaction(self):
        op=ErgunEOSSpatialRHS(build_model(),reaction_enabled=False)
        c,t=op.initial_fields()
        rng=np.random.default_rng(31)
        c*=rng.uniform(.995,1.005,size=c.shape)
        c,t=c.copy(),t.copy()
        dc,_=unpack_state(op(0,pack_state(c,t)),op.ns,op.nz,op.nr)
        v=np.pi*(op.r_edges[1:]**2-op.r_edges[:-1]**2)*op.dz
        lhs=np.sum(op.eps*dc*v[None,None,:],axis=(1,2))
        u=op.flow.snapshot(c,t).face_velocity_m_s
        f=op._convective_flux(c,u)
        dispersion=2*op.eps*op.dax*(op.active_inlet_concentrations_mol_m3[:,None]-c[:,0,:])/op.dz
        area=np.pi*(op.r_edges[1:]**2-op.r_edges[:-1]**2)
        rhs=np.sum((f[:,0,:]+dispersion-f[:,-1,:])*area[None,:],axis=1)
        np.testing.assert_allclose(lhs,rhs,rtol=2e-10,atol=1e-8)

    def test_isothermal_flow_solver_runs(self):
        sol=build_model().solve()
        self.assertEqual(sol.numerical_method,'transient_mol_ergun_eos')
        self.assertEqual(sol.axial_pressure_Pa.shape,(3,8))
        self.assertEqual(sol.axial_face_velocity_m_s.shape,(3,9))
        np.testing.assert_allclose(sol.temperature_K,550.,atol=1e-7,rtol=0)
        self.assertLess(np.max(sol.max_radial_pressure_spread_relative_by_time),1e-9)
        self.assertTrue(np.all(sol.axial_face_velocity_m_s>0))
        self.assertTrue(np.isfinite(sol.nfev))

    def test_reaction_coupled_run_increases_temperature(self):
        model=build_model(reaction_enabled=True,t_end_s=.01)
        sol=model.solve()
        self.assertGreater(np.max(sol.temperature_K[-1]),np.max(sol.temperature_K[0]))
        self.assertTrue(np.all(sol.axial_pressure_Pa>0))
        self.assertTrue(np.all(np.isfinite(sol.axial_face_velocity_m_s)))
        self.assertTrue(np.all(np.isfinite(sol.concentration_mol_m3['CO2'])))

    def test_composition_step_works_with_pressure_velocity_feedback(self):
        model=build_model(inlet_step_time_s=.005,
                          inlet_step_mole_fractions={"CO2":.1,"H2":.78,"N2":.12})
        sol=model.solve()
        self.assertEqual(sol.inlet_step_time_s,.005)
        self.assertEqual(sol.t_s[-1],.01)
        self.assertTrue(np.all(np.isfinite(sol.axial_pressure_Pa)))


if __name__=='__main__': unittest.main()
