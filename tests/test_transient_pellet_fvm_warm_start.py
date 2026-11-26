"""warm-initial-guess equivalence and global sparsity safety."""
import unittest

import numpy as np

from verification.legacy.run_transient_stage10b import build
from verification.legacy.run_transient_stage10e import audit_sparsity
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS


class TestStage10EWarmStart(unittest.TestCase):
    def test_configuration_is_opt_in(self):
        cold = build(fast_jacobian=True)
        warm = build(fast_jacobian=True,warm_start=True)
        self.assertFalse(cold.inputs.grid.transient_mol.pellet_fvm_warm_start)
        self.assertTrue(warm.inputs.grid.transient_mol.pellet_fvm_warm_start)

    def test_local_perturbation_matches_cold_pellet(self):
        for film in (False,True):
            with self.subTest(film=film):
                warm_op = TwoTemperatureErgunEOSSpatialRHS(
                    build(film=film,fast_jacobian=True,warm_start=True))
                cold_op = TwoTemperatureErgunEOSSpatialRHS(
                    build(film=film,fast_jacobian=True,warm_start=False))
                c,tg,ts = warm_op.initial_two_temperature_fields()
                p = warm_op.flow.snapshot(c,tg).axial_pressure_Pa
                warm_op.pellet_fvm.evaluate(c,ts,p)
                modified = c.copy()
                modified[0,0,0] *= 1.0001
                warm = warm_op.pellet_fvm.evaluate(modified,ts,p)
                cold = cold_op.pellet_fvm.evaluate(modified,ts,p)
                np.testing.assert_allclose(warm.rate_mol_m3_catalyst_s,
                    cold.rate_mol_m3_catalyst_s,rtol=1e-9,atol=1e-8)
                self.assertGreater(warm_op.pellet_fvm.warm_attempts,0)
                self.assertLess(warm.max_species_balance_residual_mol_m3_s,1e-6)
                self.assertLess(warm.max_film_balance_residual_mol_m2_s,1e-7)

    def test_full_bdf_warm_and_cold_agree(self):
        for film in (False,True):
            with self.subTest(film=film):
                a=build(film=film,fast_jacobian=True,warm_start=False).solve()
                b=build(film=film,fast_jacobian=True,warm_start=True).solve()
                np.testing.assert_allclose(a.temperature_K,b.temperature_K,atol=1e-8,rtol=0)
                np.testing.assert_allclose(a.solid_temperature_K,b.solid_temperature_K,atol=1e-8,rtol=0)
                np.testing.assert_allclose(a.final_pellet_fvm_mean_rate_mol_m3cat_s,
                                           b.final_pellet_fvm_mean_rate_mol_m3cat_s,atol=1e-8,rtol=0)

    def test_solid_energy_has_same_axial_pressure_dependencies(self):
        op=TwoTemperatureErgunEOSSpatialRHS(build(grid=3))
        block=op.nz*op.nr
        solid_row=(op.ns+1)*block + 0
        distant_radial_same_z=op.nr-1
        distant_radial_other_z=block-1
        mask=op.jac_sparsity()
        self.assertEqual(int(mask[solid_row,distant_radial_same_z]),1)
        self.assertEqual(int(mask[solid_row,distant_radial_other_z]),0)

    def test_numeric_global_sparsity_spot_check(self):
        for film in (False,True):
            with self.subTest(film=film):
                report=audit_sparsity(film=film,grid=2,samples=9)
                self.assertLessEqual(report['max_relative_undeclared_derivative'],1e-5)


if __name__ == '__main__':
    unittest.main()
