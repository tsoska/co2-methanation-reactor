"""Tests for discontinuous inlet composition and conservative species FVM."""
import unittest
import numpy as np

from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._rhs import TransientSpatialRHS
from src.models.reactor_2d.solvers.transient._state import pack_state, unpack_state


class TestInletStep(unittest.TestCase):
    def model(self, **settings):
        settings = {"solver_type":"transient_mol", "algorithm_mode":"normal",
                    "Nz":8,"Nr":3,"reaction_enabled":False,
                    "t_end_s":.4,"n_time_outputs":9,**settings}
        cfg=FullChemistry2DConfig.from_flat(**settings)
        return FullChemistry2DReactorModel.from_reactor_params(
            MethanationReactorParams(h_wall=0.0,T_cool=550.0),2.0,.025,config_2d=cfg)

    def test_invalid_step_requires_fractions(self):
        m=self.model(inlet_step_time_s=.1)
        with self.assertRaisesRegex(ValueError, "Both inlet_step"):
            m.solve()

    def test_invalid_mole_fractions_rejected(self):
        m=self.model(inlet_step_time_s=.1,inlet_step_mole_fractions={"CO2":.4,"H2":.4})
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            m.solve()

    def test_nonreacting_step_flows_downstream(self):
        m=self.model(inlet_step_time_s=.05,
                     inlet_step_mole_fractions={"CO2":.1,"H2":.78,"N2":.12})
        sol=m.solve()
        c=sol.concentration_mol_m3
        total=sum(c.values())
        inlet_co2=c['CO2'][: ,0,:]/total[:,0,:]
        outlet_co2=c['CO2'][:,-1,:]/total[:,-1,:]
        self.assertAlmostEqual(outlet_co2[0].mean(),.2,places=6)
        self.assertLess(inlet_co2[-1].mean(),.11)
        self.assertLess(outlet_co2[-1].mean(),.15)
        self.assertLess(sol.max_eos_relative_mismatch_by_time.max(),2e-6)
        self.assertTrue(np.all(np.isfinite(sol.temperature_K)))
        np.testing.assert_allclose(sol.temperature_K,550.,rtol=0,atol=1e-6)

    def test_nonreactive_fvm_integral_species_balance(self):
        m=self.model()
        op=TransientSpatialRHS(m,reaction_enabled=False)
        c,T=op.initial_fields()
        rng=np.random.default_rng(21)
        c*=rng.uniform(.7,1.2,c.shape)
        y=pack_state(c,T)
        derivative=op(0.,y)
        cdot,_=unpack_state(derivative,op.ns,op.nz,op.nr)
        areas=np.pi*(op.r_edges[1:]**2-op.r_edges[:-1]**2)
        volume=op.dz*areas
        lhs=np.sum(op.eps*cdot*volume[None,None,:],axis=(1,2))
        u=op.frozen.velocity_m_s
        inlet=op.frozen.inlet_concentrations_mol_m3
        inlet_flux=u*inlet[:,None]+2*op.eps*op.dax*(inlet[:,None]-c[:,0,:])/op.dz
        outlet_flux=u*c[:,-1,:]
        rhs=np.sum((inlet_flux-outlet_flux)*areas[None,:],axis=1)
        np.testing.assert_allclose(lhs,rhs,rtol=1e-10,atol=1e-9)

    def test_exact_step_timestamp_is_output(self):
        m=self.model(t_end_s=.2,n_time_outputs=5,
                     inlet_step_time_s=.1,
                     inlet_step_mole_fractions={"CO2":.1,"H2":.78,"N2":.12})
        sol=m.solve()
        self.assertEqual(sol.temperature_K.shape,(5,8,3))
        self.assertEqual(sol.t_s[2],.1)
        self.assertTrue(np.all(np.isfinite(sol.temperature_K)))

if __name__=='__main__': unittest.main()
