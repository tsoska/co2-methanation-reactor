"""conservative cylindrical comparison norms and sweep regression."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from verification.legacy.run_transient_stage10b import build
from verification.legacy.run_transient_stage10i import (
    _parse_factors, _parse_grids, _parse_shells, run_stage10i,
)
from src.models.reactor_2d.solvers.transient.grid_error_metrics import (
    axisymmetric_field_errors, solution_field_errors,
)


class TestStage10I(unittest.TestCase):
    def test_volume_weighting_of_radial_annuli(self):
        a = np.zeros((1, 1))
        b = np.array([[1., 0.]])
        errors = axisymmetric_field_errors(a, b, radius_m=2., length_m=5.)
        # Inner half-radius annulus occupies only 1/4 of the cross-section.
        self.assertAlmostEqual(errors['L1'], .25, places=14)
        self.assertAlmostEqual(errors['L2'], .5, places=14)
        self.assertEqual(errors['Linf'], 1.)

    def test_piecewise_constant_fields_match_under_exact_refinement(self):
        coarse = np.array([[[1., 2.], [3., 4.]],
                           [[5., 6.], [7., 8.]]])
        refined = np.repeat(np.repeat(coarse, 2, axis=-2), 2, axis=-1)
        errors = axisymmetric_field_errors(coarse, refined, .025, 2.)
        self.assertEqual(errors['L1'], 0.)
        self.assertEqual(errors['L2'], 0.)
        self.assertEqual(errors['Linf'], 0.)

    def test_input_validation_and_independent_rectangular_grids(self):
        self.assertEqual(_parse_grids('2x2,3x2,3x4'), [(2, 2), (3, 2), (3, 4)])
        self.assertEqual(_parse_shells('4,6,8'), [4, 6, 8])
        self.assertEqual(_parse_factors('1,0.3,0.1'), [1., .3, .1])
        with self.assertRaisesRegex(ValueError, 'increasing'):
            _parse_grids('3x3,2x2')
        with self.assertRaisesRegex(ValueError, 'start at 1'):
            _parse_factors('0.1,0.01')
        with self.assertRaisesRegex(ValueError, 'strictly'):
            _parse_shells('4,4')
        self.assertEqual(build(grid=2, nz=3, nr=2).inputs.grid.basic.Nz, 3)

    def test_convergence_sweeps_reuse_baseline_and_save_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            summary = run_stage10i(
                reactor_grids='2x2,3x2', pellet_shells='4,5',
                tolerance_factors='1,0.1', studies='all',
                film=False, t_end=.0002, outputs=3, plots=False,
                output_dir=folder)
            self.assertEqual(set(summary['studies']), {'reactor', 'pellet', 'time'})
            self.assertEqual(len(summary['runs']), 4)  # common baseline runs ONCE
            self.assertEqual(summary['baseline_case_id'], 'case_000')
            for name, group in summary['studies'].items():
                self.assertEqual(len(group['levels']), 2, msg=name)
                self.assertIsNotNone(group['levels'][0]['difference_to_finest'])
                self.assertIsNone(group['levels'][1]['difference_to_finest'])
            for run in summary['runs'].values():
                self.assertLess(run['endpoint']['species_budget_max_defect_mol_s'],1e-11)
                self.assertLess(run['endpoint']['energy_budget_defect_W'],1e-7)
                self.assertLess(abs(run['endpoint']['CO2_balance_defect_mol_s']),1e-11)
                self.assertAlmostEqual(run['endpoint']['inlet_total_FVM_mol_s'],.2,places=11)
            self.assertEqual(len(list(Path(folder).glob('*.json'))), 1)
            self.assertEqual(len(list(Path(folder).glob('*.csv'))), 1)
            npz = next(Path(folder).glob('*.npz'))
            with np.load(npz) as arrays:
                self.assertEqual(arrays['case_001_Tg_final_K'].shape, (3, 2))
                self.assertEqual(arrays['case_001_C_CO2_final_mol_m3'].shape,(3, 2))
            saved = json.loads(next(Path(folder).glob('*.json')).read_text())
            self.assertEqual(saved['baseline_case_id'], 'case_000')

    def test_reject_incompatible_time_or_geometry(self):
        a = build(grid=2)
        b = build(grid=3)
        # Distinct shapes are supported by the metric, but time histories
        # must correspond to exactly the same physical output times.
        from types import SimpleNamespace
        sample = lambda nz, nr, times: SimpleNamespace(
            t_s=np.array(times),
            temperature_K=np.ones((len(times), nz, nr)),
            solid_temperature_K=np.ones((len(times), nz, nr)),
            concentration_mol_m3={name: np.ones((len(times), nz, nr))
                                   for name in a.species_order},
        )
        with self.assertRaisesRegex(ValueError, 'identical stored physical times'):
            solution_field_errors(a, sample(2, 2, [0., 1.]),
                                  b, sample(3, 3, [0., 2.]))


if __name__ == '__main__':
    unittest.main()
