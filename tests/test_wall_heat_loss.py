"""exact production Robin wall-flux extraction tests."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from verification.legacy.run_transient_stage10i import run_stage10i
from verification.legacy.run_transient_stage10k import make_production_operator
from verification.legacy.run_transient_stage10n import run_stage10n
from src.models.reactor_2d.solvers.transient.wall_flux_diagnostics import (
    compare_wall_flux, wall_flux_snapshot,
)


class Stage10NTests(unittest.TestCase):
    def test_exact_robin_flux_and_wall_heat_rate_conservation(self):
        for nr, power in ((3, 1.), (6, 2.), (12, 2.)):
            op = make_production_operator(nr, power)
            ts = np.full((op.nz, op.nr), 550.)
            record = wall_flux_snapshot(ts, op)
            expected = op.wall_h_eff * (550. - op.twall)
            self.assertAlmostEqual(record['mean_outward_heat_flux_W_m2'], expected)
            self.assertAlmostEqual(record['wall_heat_loss_W'],
                                   expected*2*np.pi*op.r_edges[-1]*op.nz*op.dz)
            self.assertLess(record['discrete_wall_energy_defect_W'], 1e-10)
            self.assertLess(record['conduction_vs_robin_max_defect_W_m2'], 1e-7)
            self.assertGreater(record['solid_wall_surface_temperature_K'][0], op.twall)
            self.assertLess(record['solid_wall_surface_temperature_K'][0], 550.)

    def test_zero_wall_gradient_and_sign(self):
        op = make_production_operator(8, 2.)
        record = wall_flux_snapshot(np.full((op.nz, op.nr), op.twall), op)
        self.assertEqual(record['wall_heat_loss_W'], 0.)
        cold = wall_flux_snapshot(np.full((op.nz, op.nr), op.twall-5.), op)
        self.assertLess(cold['wall_heat_loss_W'], 0.)

    def test_compare_profiles_requires_matching_axial_cells(self):
        a = {'axial_z_m': [1., 3.], 'outward_heat_flux_W_m2': [2., 4.],
             'wall_heat_loss_W': 12.}
        b = {'axial_z_m': [1., 3.], 'outward_heat_flux_W_m2': [4., 4.],
             'wall_heat_loss_W': 16.}
        stats = compare_wall_flux(a, b)
        self.assertEqual(stats['wall_flux_axial_L1_W_m2'], 1.)
        self.assertAlmostEqual(stats['wall_flux_axial_L2_W_m2'], np.sqrt(2.))
        self.assertEqual(stats['wall_heat_loss_relative_difference'], .25)
        with self.assertRaisesRegex(ValueError, 'identical axial'):
            compare_wall_flux(a, b | {'axial_z_m': [1., 4.]})

    def test_real_saved_reacting_bdf_solution_and_plot(self):
        # Integration check: create tiny true Stage 10I results, then run 10N
        # ONLY on the saved .npz/.json, without rerunning the reactor inside 10N.
        with tempfile.TemporaryDirectory(prefix='stage10n_test_') as tmp:
            folder = Path(tmp)
            run_stage10i(reactor_grids='2x2,2x3', pellet_shells='4,6',
                         tolerance_factors='1,0.1', studies='reactor',
                         film=True, radial_stretch_power=2., t_end=.0002,
                         outputs=3, plots=False, output_dir=folder/'runs')
            npz = next((folder/'runs').glob('*.npz'))
            result = run_stage10n(inputs=[str(npz)], output_dir=folder/'flux', plots=True)
            self.assertEqual([entry['Nr'] for entry in result['levels']], [2, 3])
            self.assertEqual(len(result['consecutive_comparisons']), 1)
            for entry in result['levels']:
                self.assertTrue(np.isfinite(entry['wall']['wall_heat_loss_W']))
                self.assertLess(entry['wall']['discrete_wall_energy_defect_W'], 1e-9)
                self.assertLess(entry['wall']['conduction_vs_robin_max_defect_W_m2'], 1e-7)
            self.assertTrue((folder/'flux'/'stage10n_wall_flux.json').exists())
            self.assertTrue((folder/'flux'/'stage10n_wall_flux_summary.csv').exists())
            self.assertTrue((folder/'flux'/'stage10n_wall_flux_profiles.csv').exists())
            self.assertTrue((folder/'flux'/'stage10n_wall_flux.png').exists())


if __name__ == '__main__':
    unittest.main()
