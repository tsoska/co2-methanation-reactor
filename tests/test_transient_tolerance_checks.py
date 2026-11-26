"""Patch 10F regression tests: physical-time outputs, histories and budgets."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from verification.legacy.run_transient_stage10b import build
from verification.legacy.run_transient_stage10f import run_stage10f
from src.models.reactor_2d.solvers.transient.transient_history import (
    compare_histories,history_from_result,kinetic_and_budget_samples,
)


class TestStage10F(unittest.TestCase):
    def test_default_10e_settings_unchanged(self):
        model=build()
        cfg=model.inputs.grid.transient_mol
        self.assertEqual(cfg.t_end_s,0.0002)
        self.assertEqual(cfg.n_time_outputs,2)
        self.assertEqual(cfg.time_solver_max_step_s,0.0002)

    def test_t_end_and_output_spacing_are_configurable(self):
        model=build(t_end_s=0.005,n_time_outputs=6,max_step_s=None)
        cfg=model.inputs.grid.transient_mol
        self.assertEqual(cfg.t_end_s,0.005)
        self.assertEqual(cfg.n_time_outputs,6)
        self.assertIsNone(cfg.time_solver_max_step_s)
        result=model.solve()
        np.testing.assert_allclose(result.t_s,np.linspace(0,0.005,6))

    def test_history_and_apparent_conversion(self):
        model=build(warm_start=True)
        result=model.solve()
        history=history_from_result(model,result)
        self.assertEqual(history['Tg_max_K'].shape,(2,))
        self.assertEqual(history['solid_hotspot_z_m'].shape,(2,))
        self.assertTrue(np.isfinite(history['CO2_inventory_mol']).all())
        self.assertTrue(np.isfinite(history['CO2_apparent_outlet_conversion']).all())
        self.assertLessEqual(np.max(history['solid_hotspot_r_m']),model.inputs.geometry.radius_m)

    def test_identical_histories_have_zero_difference(self):
        model=build(warm_start=True)
        result=model.solve()
        diff=compare_histories(model,result,result)
        for values in diff.values():
            np.testing.assert_allclose(values,0.,atol=0.)

    def test_species_and_energy_budgets(self):
        model=build(warm_start=True,fast_jacobian=True)
        result=model.solve()
        diagnostics=kinetic_and_budget_samples(model,result,rate_samples=2,audit_samples=2)
        self.assertEqual(len(diagnostics['budgets']),2)
        self.assertTrue(np.isfinite(diagnostics['rate_max_mol_m3cat_s']).all())
        self.assertTrue(np.isfinite(diagnostics['CO2_reaction_consumption_mol_s']).all())
        for budget in diagnostics['budgets']:
            self.assertLess(budget['max_species_rate_defect_mol_s'],1e-7)
            self.assertLess(abs(budget['total_energy_rate_defect_W']),1e-6)

    def test_runner_creates_summary_and_arrays(self):
        with TemporaryDirectory() as directory:
            report=run_stage10f(grid=2,film=False,t_end=0.001,outputs=5,
                                rate_samples=3,audit_samples=2,plots=False,
                                output_dir=directory)
            self.assertLess(report['max_energy_rate_defect_W'],1e-6)
            self.assertIsNotNone(report['cold_warm_comparison'])
            files={path.suffix for path in Path(directory).iterdir()}
            self.assertEqual(files,{'.json','.npz'})
            payload=json.loads(next(Path(directory).glob('*.json')).read_text(encoding='utf8'))
            self.assertEqual(payload['n_time_outputs'],5)
            with np.load(next(Path(directory).glob('*.npz'))) as arrays:
                self.assertEqual(arrays['gas_temperature_warm_K'].shape[0],5)
                self.assertIn('CO2_apparent_outlet_conversion',arrays.files)

    def test_warm_only_is_supported(self):
        with TemporaryDirectory() as directory:
            report=run_stage10f(grid=2,warm_only=True,t_end=0.0002,
                                outputs=2,rate_samples=2,audit_samples=0,
                                plots=False,output_dir=directory)
            self.assertIsNone(report['wall_cold_s'])
            self.assertIsNone(report['speedup_cold_over_warm'])

    def test_stricter_tolerance_reference(self):
        with TemporaryDirectory() as directory:
            report=run_stage10f(grid=2,warm_only=True,tight_reference=True,
                                t_end=0.001,outputs=4,rate_samples=2,
                                audit_samples=0,plots=False,output_dir=directory)
            reference=report['tighter_BDF_reference']
            self.assertIsNotNone(reference)
            self.assertEqual(reference['rtol'],report['rtol']/10.)
            self.assertTrue(np.isfinite(reference['comparison_to_base_warm']['max_abs_Tg_difference_K']))


if __name__=='__main__':
    unittest.main()
