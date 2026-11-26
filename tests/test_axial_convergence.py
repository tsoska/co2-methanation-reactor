"""Stage 10O axial conservative projection and offline reconstruction tests."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from verification.legacy.run_transient_stage10i import run_stage10i
from verification.legacy.run_transient_stage10m import FIELDS
from verification.legacy.run_transient_stage10o import run_stage10o
from src.models.reactor_2d.solvers.transient.axial_restriction import (
    axial_wall_flux_errors, radially_volume_averaged_axial_profile,
    restrict_axial_wall_flux,
)


class Stage10OTests(unittest.TestCase):
    def test_exact_axial_segment_restriction_and_wall_heat_conservation(self):
        zc = np.array([0., 1., 2.])
        zf = np.array([0., .4, 1.25, 2.])
        qf = np.array([1., 3., 4.])
        restriction = restrict_axial_wall_flux(qf, fine_z_faces=zf, coarse_z_faces=zc)
        np.testing.assert_allclose(restriction, [2.2, 3.75])
        result = axial_wall_flux_errors(restriction, qf, coarse_z_faces=zc,
                                        fine_z_faces=zf, radius_m=.0125)
        self.assertLess(result['L2_W_m2'], 1e-12)
        self.assertLess(result['projection_heat_rate_defect_W'], 1e-12)
        self.assertLess(result['wall_power_absolute_difference_W'], 1e-12)

    def test_annulus_weighted_axial_fvm_means(self):
        # The outer half-radius annulus has 3x the inner annulus volume.
        field = np.array([[1., 5.], [10., 2.]])
        averages = radially_volume_averaged_axial_profile(field, [0., .5, 1.])
        np.testing.assert_allclose(averages, [4., 4.])

    @staticmethod
    def _synthetic_source(folder, stem, grids):
        path = folder / f'{stem}.npz'
        arrays = {}
        levels = []
        runs = {}
        R = .0125
        for i, (nz, nr) in enumerate(grids):
            cid = f'case_{i:03d}'
            levels.append({'case_id': cid, 'label': f'{nz}x{nr}'})
            runs[cid] = {'Nz': nz, 'Nr': nr, 'pellet_shells': 4,
                         'rtol': 1e-5, 'atol': 1e-7,
                         'endpoint': {'Ts_max_K': 550.,
                                      'CO2_fvm_boundary_deficit': .1}}
            radial_parameter = np.linspace(0., 1., nr+1)
            arrays[f'{cid}_r_edges_m'] = R*(1.-(1.-radial_parameter)**2.)
            arrays[f'{cid}_z_m'] = (np.arange(nz)+.5)*(2./nz)
            arrays[f'{cid}_time_s'] = np.array([0., .1])
            for name, suffix in FIELDS.items():
                arrays[f'{cid}_{suffix}'] = np.full((nz, nr), 550.)
        np.savez_compressed(path, **arrays)
        (folder/f'{stem}.json').write_text(json.dumps({
            'model': 'stage10i_numerical_convergence',
            'film': True, 'inlet_flow_mode': 'fixed_molar_flow',
            'radial_stretch_power': 2., 't_end_s': .1, 'outputs': 2,
            'max_step_s': None, 'outlet_pressure_bar_override': None,
            'runs': runs, 'studies': {'reactor': {'levels': levels}},
        }), encoding='utf8')
        return str(path)

    def test_reuses_radial_baseline_filters_nr_and_plots(self):
        with tempfile.TemporaryDirectory(prefix='stage10o_test_') as tmp:
            folder = Path(tmp)
            old_radial = self._synthetic_source(folder, 'radial', [(3, 10), (3, 12)])
            new_axial = self._synthetic_source(folder, 'axial', [(4, 12), (6, 12)])
            data = run_stage10o(inputs=[old_radial, new_axial], nr=12,
                                output_dir=folder/'results', plots=True)
            self.assertEqual([x['level'] for x in data['levels']],
                             ['3x12', '4x12', '6x12'])
            self.assertEqual(len(data['consecutive_comparisons']), 2)
            for cmp in data['consecutive_comparisons']:
                self.assertLess(cmp['comparison']['fields']['Ts_K']['L2'], 1e-12)
                self.assertLess(cmp['comparison']['wall_flux']['L2_W_m2'], 1e-8)
            self.assertTrue((folder/'results'/'stage10o_axial_convergence.json').exists())
            self.assertTrue((folder/'results'/'stage10o_axial_convergence.csv').exists())
            self.assertTrue((folder/'results'/'stage10o_axial_convergence.png').exists())
            self.assertTrue((folder/'results'/'stage10o_axial_profiles.png').exists())

    def test_small_real_reacting_axial_sweep(self):
        with tempfile.TemporaryDirectory(prefix='stage10o_reacting_') as tmp:
            folder = Path(tmp)
            run_stage10i(reactor_grids='2x2,3x2', pellet_shells='4,6',
                         tolerance_factors='1,0.1', studies='reactor',
                         film=True, radial_stretch_power=2., t_end=.0002,
                         outputs=3, plots=False, output_dir=folder/'runs')
            source = next((folder/'runs').glob('*.npz'))
            data = run_stage10o(inputs=[str(source)], nr=2,
                                output_dir=folder/'post', plots=False)
            self.assertEqual([x['Nz'] for x in data['levels']], [2, 3])
            self.assertGreaterEqual(data['consecutive_comparisons'][0]
                                    ['comparison']['fields']['Ts_K']['L2'], 0.)
            for row in data['levels']:
                self.assertLess(row['wall']['discrete_wall_energy_defect_W'], 1e-9)


if __name__ == '__main__':
    unittest.main()
