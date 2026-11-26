"""Tests for conservative frozen-flow 2D transient stage.

Run: uv run python -m unittest discover -s tests -p 'test_transient*.py' -v
"""
import unittest
from dataclasses import replace
import numpy as np

from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._state import pack_state, unpack_state
from src.models.reactor_2d.solvers.transient._rhs import TransientSpatialRHS


def model_for_test(*, reaction_enabled=True, cooling=True, **kw):
    inputs = dict(solver_type="transient_mol", algorithm_mode="normal", Nz=5,
                  Nr=4,t_end_s=.001,n_time_outputs=3, reaction_enabled=reaction_enabled,
                  **kw)
    cfg = FullChemistry2DConfig.from_flat(**inputs)
    params = MethanationReactorParams(T_cool=500.0 if cooling else 550.0)
    return FullChemistry2DReactorModel.from_reactor_params(params, 2.0, .025, config_2d=cfg)


class TestPhysicalTimeMOL(unittest.TestCase):
    def test_pack_round_trip(self):
        x=np.arange(3*5*4,dtype=float).reshape((3,5,4))
        t=np.full((5,4),550.)
        a,b=unpack_state(pack_state(x,t),3,5,4)
        np.testing.assert_array_equal(a,x)
        np.testing.assert_array_equal(b,t)

    def test_uniform_no_reaction_no_cooling_is_equilibrium(self):
        model=model_for_test(reaction_enabled=False,cooling=False)
        op=TransientSpatialRHS(model,reaction_enabled=False)
        c,t=op.initial_fields()
        np.testing.assert_allclose(op(0,pack_state(c,t)),0.0,atol=1e-11)
        sol=model.solve()
        for x in sol.concentration_mol_m3.values():
            self.assertTrue(np.all(np.isfinite(x)))
        np.testing.assert_allclose(sol.temperature_K,550.,rtol=0,atol=1e-8)
        self.assertLess(sol.max_eos_relative_mismatch_by_time[-1],1e-8)

    def test_reaction_source_stoichiometry_and_heat_sign(self):
        model=model_for_test(reaction_enabled=True,cooling=False)
        op=TransientSpatialRHS(model,reaction_enabled=True)
        c,t=op.initial_fields()
        s,q=op.reaction_sources(c,t)
        self.assertGreater(q.mean(),0.)
        self.assertLess(s[0].mean(),0.)
        np.testing.assert_allclose(s[1],4*s[0],rtol=1e-10,atol=1e-9)
        np.testing.assert_allclose(s[2],-s[0],rtol=1e-10,atol=1e-9)
        np.testing.assert_allclose(s[3],-2*s[0],rtol=1e-10,atol=1e-9)
        self.assertTrue(np.all(s[4]==0))

    def test_radial_diffusion_weighted_conservative(self):
        model=model_for_test(reaction_enabled=False)
        op=TransientSpatialRHS(model, reaction_enabled=False)
        f=np.random.default_rng(12).uniform(size=(op.nz,op.nr))
        term=op._radial_divergence(f,3.2)
        volume_weights=op.radial_denominator
        np.testing.assert_allclose(np.sum(term*volume_weights[None,:],axis=1),0.,atol=1e-12)

    def test_wall_only_cools_outer_ring(self):
        model=model_for_test(reaction_enabled=False,cooling=True)
        op=TransientSpatialRHS(model,reaction_enabled=False)
        c,t=op.initial_fields()
        dy=op(0,pack_state(c,t))
        _,tdot=unpack_state(dy,op.ns,op.nz,op.nr)
        self.assertTrue(np.all(tdot[:,:-1] == 0))
        self.assertTrue(np.all(tdot[:,-1] < 0))

    def test_boundary_step_is_advected(self):
        model=model_for_test(reaction_enabled=False,cooling=False)
        op=TransientSpatialRHS(model,reaction_enabled=False)
        c,t=op.initial_fields()
        c[0]*=.50
        dy=op(0,pack_state(c,t))
        cdot,_=unpack_state(dy,op.ns,op.nz,op.nr)
        self.assertTrue(np.all(cdot[0,0,:]>0))
        self.assertTrue(np.allclose(cdot[0,1:,:],0))

    def test_solver_runs_chemistry(self):
        model=model_for_test(reaction_enabled=True,cooling=False)
        sol=model.solve()
        self.assertEqual(sol.temperature_K.shape,(3,5,4))
        self.assertGreater(sol.temperature_K[-1].mean(),sol.temperature_K[0].mean())
        self.assertLess(sol.concentration_mol_m3['CO2'][-1].mean(),sol.concentration_mol_m3['CO2'][0].mean())
        self.assertEqual(sol.t_s[-1],.001)


if __name__=='__main__':
    unittest.main()
