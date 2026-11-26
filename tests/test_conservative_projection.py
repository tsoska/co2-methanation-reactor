"""Stage 10M conservative restriction and saved-run postprocessing tests."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from verification.legacy.run_transient_stage10m import FIELDS, run_stage10m
from src.models.reactor_2d.solvers.transient.conservative_restriction import (
    conservative_restrict, restricted_field_errors,
)


class Stage10MTests(unittest.TestCase):
    def test_exact_fv_step_refinement_and_volume_weighting(self):
        # Original coarse field has one annulus, while fine contains two rings.
        # Fine means (0,4) with radial volume fractions (1/4,3/4) imply mean 3.
        coarse = np.array([[3.]])
        fine = np.array([[0., 4.]])
        kwargs = {'coarse_z_faces': [0., 2.], 'coarse_r_faces': [0., 1.],
                  'fine_z_faces': [0., 2.], 'fine_r_faces': [0., .5, 1.]}
        restricted = conservative_restrict(fine, **kwargs)
        np.testing.assert_allclose(restricted, coarse, atol=1e-14)
        errors = restricted_field_errors(coarse, fine, **kwargs)
        self.assertAlmostEqual(errors['L2'], 0., places=14)
        self.assertAlmostEqual(errors['Linf'], 0., places=14)
        self.assertLess(errors['projection_integral_defect_without_pi'], 1e-14)

    def test_nonnested_stretched_annuli_and_axial_faces_preserve_integral(self):
        zc = np.array([0., .7, 2.])
        zf = np.array([0., .35, 1.25, 2.])
        rc = np.array([0., .7, 1.])
        rf = np.array([0., .27, .61, .86, 1.])
        f = np.arange(12, dtype=float).reshape(3, 4)
        projected = conservative_restrict(f, coarse_z_faces=zc,
                                           coarse_r_faces=rc,
                                           fine_z_faces=zf, fine_r_faces=rf)
        mass_original = np.sum(f * np.diff(zf)[:, None] * np.diff(rf**2)[None, :])
        mass_projected = np.sum(projected * np.diff(zc)[:, None] *
                                np.diff(rc**2)[None, :])
        self.assertAlmostEqual(mass_original, mass_projected, places=13)
        np.testing.assert_array_equal(projected.shape, (2, 2))
        e = restricted_field_errors(projected, f, coarse_z_faces=zc,
                                    coarse_r_faces=rc, fine_z_faces=zf,
                                    fine_r_faces=rf)
        self.assertLess(e['L2'], 1e-13)

    def test_trailing_axes_and_geometry_validation(self):
        kwargs = {'coarse_z_faces': [0., 1.], 'coarse_r_faces': [0., 1.],
                  'fine_z_faces': [0., .5, 1.],
                  'fine_r_faces': [0., .3, 1.]}
        field = np.ones((3, 2, 2))
        out = conservative_restrict(field, **kwargs)
        np.testing.assert_array_equal(out.shape, (3, 1, 1))
        np.testing.assert_allclose(out, 1)
        with self.assertRaisesRegex(ValueError, 'same radius and length'):
            conservative_restrict(field, **(kwargs | {'fine_r_faces': [0., .3, 2.]}))
        with self.assertRaisesRegex(ValueError, 'trailing axes'):
            conservative_restrict(np.ones((4, 2)), **kwargs)

    @staticmethod
    def _write_source(folder, name, cases, film=True):
        path = folder / f'{name}.npz'
        arrays = {}
        runs = {}
        levels = []
        for idx, (nr, temp) in enumerate(cases):
            cid = f'case_{idx:03d}'
            runs[cid] = {'Nz': 3, 'Nr': nr, 'pellet_shells': 4,
                         'rtol': 1e-5, 'atol': 1e-7}
            levels.append({'case_id': cid, 'label': f'3x{nr}'})
            arrays[f'{cid}_z_m'] = np.array([1/3, 1, 5/3])
            arrays[f'{cid}_r_edges_m'] = np.linspace(0., 1., nr+1)
            arrays[f'{cid}_time_s'] = np.array([0., .1])
            for field, suffix in FIELDS.items():
                arrays[f'{cid}_{suffix}'] = np.full((3, nr), temp)
        np.savez_compressed(path, **arrays)
        (folder / f'{name}.json').write_text(json.dumps({
            'model': 'stage10i_numerical_convergence',
            'film': film, 'inlet_flow_mode': 'fixed_molar_flow',
            'radial_stretch_power': 1., 't_end_s': .1,
            'max_step_s': None, 'outlet_pressure_bar_override': None,
            'runs': runs, 'studies': {'reactor': {'levels': levels}},
        }), encoding='utf8')
        return str(path)

    def test_offline_reads_two_files_and_repeated_intermediate_grid(self):
        with tempfile.TemporaryDirectory(prefix='stage10m_test_') as tmp:
            folder = Path(tmp)
            inp1 = self._write_source(folder, 'first', [(2, 550.), (4, 550.)])
            inp2 = self._write_source(folder, 'second', [(4, 550.), (6, 549.5)])
            output = run_stage10m(inputs=[inp1, inp2],
                                  output_dir=folder / 'out', plots=True)
            self.assertEqual(output['levels'], ['3x2', '3x4', '3x6'])
            self.assertEqual(len(output['repeated_case_consistency']), 1)
            self.assertLess(output['comparisons'][0]['restricted_field_norms']['Ts_K']['L2'], 1e-12)
            self.assertAlmostEqual(output['comparisons'][1]['restricted_field_norms']['Ts_K']['L2'], .5)
            self.assertTrue((folder/'out'/'stage10m_restriction.json').exists())
            self.assertTrue((folder/'out'/'stage10m_restriction.csv').exists())
            self.assertTrue((folder/'out'/'stage10m_restriction.png').exists())

    def test_refuses_different_experimental_conditions(self):
        with tempfile.TemporaryDirectory(prefix='stage10m_test_') as tmp:
            folder = Path(tmp)
            first = self._write_source(folder, 'film', [(2, 550.)], film=True)
            second = self._write_source(folder, 'no_film', [(4, 550.)], film=False)
            with self.assertRaisesRegex(ValueError, 'film'):
                run_stage10m(inputs=[first, second],
                             output_dir=folder/'out', plots=False)


if __name__ == '__main__':
    unittest.main()
