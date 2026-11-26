"""FVM boundary budgets and controlled rate contrasts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from verification.legacy.run_transient_stage10b import build
from verification.legacy.run_transient_stage10g import run_stage10g
from src.models.reactor_2d.solvers.transient.co2_balance import (
    co2_balance_history, rate_attribution_history,
)


class TestStage10G(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build(grid=2, film=True, warm_start=True, fast_jacobian=True,
                          t_end_s=.001, n_time_outputs=5, max_step_s=None)
        cls.result = cls.model.solve()

    def test_semidiscrete_co2_balance_and_identical_conversion_split(self):
        b = co2_balance_history(self.model, self.result)
        self.assertEqual(len(b['time_s']), 5)
        self.assertLess(np.max(np.abs(b['CO2_balance_defect_mol_s'])), 1e-10)
        np.testing.assert_allclose(b['CO2_X_fvm_boundary'],
                                   b['CO2_X_reaction']+b['CO2_X_inventory'],
                                   atol=1e-12, rtol=1e-12)
        self.assertTrue(np.isfinite(b['CO2_inlet_fvm_over_nominal']).all())
        self.assertTrue(np.isfinite(b['CO2_integrated_inventory_defect_mol']).all())

    def test_boundary_flux_subcomponents_sum_to_total(self):
        b = co2_balance_history(self.model, self.result)
        np.testing.assert_allclose(b['CO2_inlet_fvm_mol_s'],
            b['CO2_inlet_advective_mol_s']+b['CO2_inlet_diffusive_mol_s'],
            rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(b['CO2_outlet_fvm_mol_s'],
            b['CO2_outlet_advective_mol_s']+b['CO2_outlet_diffusive_mol_s'],
            rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(b['CO2_outlet_diffusive_mol_s'], 0., atol=0.)

    def test_rate_attribution_adds_exactly_at_initial_maximum_cell(self):
        a = rate_attribution_history(self.model, self.result, samples=5)
        base = a['initial_rate_at_cell_mol_m3cat_s']
        np.testing.assert_allclose(
            a['rate_actual_mol_m3cat_s']-base,
            a['rate_effect_temperature_mol_m3cat_s']
            +a['rate_effect_composition_pressure_mol_m3cat_s'],
            rtol=1e-12, atol=1e-10)
        self.assertEqual(a['initial_peak_cell_iz'], 0)
        self.assertTrue(np.isfinite(a['pressure_at_cell_bar']).all())
        self.assertAlmostEqual(a['rate_actual_mol_m3cat_s'][0], base, places=9)

    def test_rate_attribution_rejects_zero_samples(self):
        with self.assertRaises(ValueError):
            rate_attribution_history(self.model, self.result, samples=0)

    def test_runner_saves_plots_optional_and_full_diagnostics(self):
        with TemporaryDirectory() as tmp:
            report = run_stage10g(grid=2, film=False, t_end=.0002,
                                  outputs=3, rate_samples=3,
                                  audit_samples=0, plots=False, output_dir=tmp)
            self.assertIsNone(report['wall_cold_s'])
            self.assertIsNone(report['tighter_BDF_reference'])
            self.assertLess(report['CO2_max_abs_semidiscrete_budget_defect_mol_s'], 1e-10)
            npz = next(Path(tmp).glob('*.npz'))
            payload = json.loads(next(Path(tmp).glob('*.json')).read_text())
            self.assertEqual(payload['outputs'], 3)
            self.assertEqual(len(list(Path(tmp).iterdir())), 2)
            with np.load(npz) as data:
                self.assertIn('budget_CO2_X_reaction', data.files)
                self.assertIn('attribution_rate_effect_temperature_mol_m3cat_s', data.files)
                self.assertEqual(data['gas_temperature_K'].shape, (3,2,2))

    def test_runner_optional_global_comparisons(self):
        with TemporaryDirectory() as tmp:
            report = run_stage10g(grid=2, film=False, t_end=.0002,
                                  outputs=2, rate_samples=2, audit_samples=0,
                                  cold_check=True, tight_reference=True,
                                  plots=False, output_dir=tmp)
            self.assertIsNotNone(report['wall_cold_s'])
            self.assertIsNotNone(report['cold_warm_comparison'])
            self.assertAlmostEqual(report['tighter_BDF_reference']['rtol'], 1e-6, places=12)
            self.assertLess(report['cold_warm_comparison']['max_abs_Ts_difference_K'], 1e-5)


if __name__ == '__main__':
    unittest.main()
