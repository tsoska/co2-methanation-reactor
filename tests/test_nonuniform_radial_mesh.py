"""Stage 10L regression tests for nonuniform radial cylindrical FVM."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from verification.legacy.run_transient_stage10b import build
from verification.legacy.run_transient_stage10k import (AnalyticalCylinder, make_production_operator,
                                    production_matrix, solve_radial_only, weighted_errors)
from verification.legacy.run_transient_stage10l import _positive_counts, _powers, run_stage10l
from src.numerics.grids.radial_grid import RadialGrid


class Stage10LTests(unittest.TestCase):
    def test_default_uniform_exact_backwards_compatibility(self):
        for n in [2, 3, 6, 15]:
            old = RadialGrid.unit_interval(n, 0.0125)
            new = RadialGrid.wall_stretched(n, 0.0125, 1.0)
            np.testing.assert_array_equal(old.edges, new.edges)
            np.testing.assert_array_equal(old.cell_centers, new.cell_centers)
            np.testing.assert_array_equal(old.area_weights, new.area_weights)
            op = make_production_operator(n)
            np.testing.assert_allclose(op.radial_center_distances, op.dr,
                                       atol=1e-15, rtol=0)
            self.assertAlmostEqual(op.wall_center_distance, op.dr / 2, places=14)

    def test_invalid_powers_and_nontransient_guard(self):
        for bad in [-0.1, 0.8, 4.1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                RadialGrid.wall_stretched(10, 0.0125, bad)
        with self.assertRaises(ValueError):
            build(nz=2, nr=6, radial_stretch_power=0.0)
        for bad in ['2,2', 'a', '1', '3,2']:
            with self.assertRaises(ValueError):
                _positive_counts(bad)
        for bad in ['1', '1,1.5,1.5', '1,5', '2,3']:
            with self.assertRaises(ValueError):
                _powers(bad)

    def test_annulus_partition_and_wall_resistance(self):
        n = 10
        op = make_production_operator(n, 2.0)
        self.assertAlmostEqual(float(np.sum(op.radial_denominator)), op.r_edges[-1]**2)
        self.assertAlmostEqual(float(np.sum(op.model.weights)), 1.0)
        self.assertTrue(np.all(op.radial_center_distances > 0))
        self.assertLess(op.radial_cell_widths[-1], op.radial_cell_widths[0])
        self.assertAlmostEqual(1/op.wall_h_eff,
                               1/op.hwall + op.wall_center_distance/op.lr, places=13)

    def test_constant_field_radial_diffusion_is_zero_before_wall(self):
        op = make_production_operator(12, 2.0)
        field = np.full((op.nz, op.nr), 123.0)
        np.testing.assert_allclose(op._radial_divergence(field, 0.5), 0, atol=1e-12)
        self.assertAlmostEqual(float(op._divergence(np.zeros((op.nz+1,op.nr)),
                                                    np.zeros((op.nz,op.nr+1))).sum()), 0.)

    def test_spatial_matrix_exact_volume_balance(self):
        op = make_production_operator(14, 2.2)
        matrix = production_matrix(op).toarray()
        # For arbitrary field, the volume-weighted sum of intercell fluxes
        # cancels exactly; only the external Robin heat transfer remains.
        rng = np.random.default_rng(42)
        theta = rng.standard_normal(op.nr)
        rate = op.solid_rho_cp * (np.pi*op.radial_denominator) @ (matrix @ theta)
        wall = 2*np.pi*op.r_edges[-1]*op.wall_h_eff*theta[-1]
        self.assertAlmostEqual(float(rate + wall), 0., places=8)

    def test_exact_robin_improves_at_same_number_of_cells(self):
        ordinary = make_production_operator(10, 1)
        stretched = make_production_operator(10, 2)
        exact = AnalyticalCylinder(radius=ordinary.r_edges[-1], k=ordinary.lr,
                                   rho_cp=ordinary.solid_rho_cp, h=ordinary.hwall,
                                   initial_temperature=550, coolant_temperature=ordinary.twall,
                                   time_s=0.1)
        def errors(op):
            fv, _ = solve_radial_only(op, initial_temperature=550, time_s=0.1)
            return (weighted_errors(fv, exact.annular_means(op.r_edges), op.r_edges)['L2_K'],
                    abs(op.wall_h_eff*(fv[-1]-op.twall)-exact.outward_wall_flux))
        l2_uniform, flux_uniform = errors(ordinary)
        l2_stretch, flux_stretch = errors(stretched)
        # Stretching is not guaranteed to halve the global error on a very
        # coarse mesh. Check improvement there and the stronger original
        # accuracy targets on a resolved, equal-cell-count pair.
        self.assertLess(l2_stretch, l2_uniform)
        self.assertLess(flux_stretch, flux_uniform / 4)
        l2_uniform, flux_uniform = errors(make_production_operator(16, 1))
        l2_stretch, flux_stretch = errors(make_production_operator(16, 2))
        self.assertLess(l2_stretch, l2_uniform / 2)
        self.assertLess(flux_stretch, flux_uniform / 4)

    def test_end_to_end_files_and_diagnostic_values(self):
        with tempfile.TemporaryDirectory(prefix='stage10l_test_') as folder:
            results = run_stage10l(grids='6,10', powers='1,1.5,2', time_s=0.1,
                                   output_dir=folder, plots=False)
            self.assertEqual(len(results['cases']), 6)
            self.assertTrue((Path(folder)/'stage10l_wall_stretched.json').exists())
            self.assertTrue((Path(folder)/'stage10l_wall_stretched.csv').exists())
            self.assertLess(max(row['relative_energy_balance_defect']
                                for row in results['cases']), 1e-10)


if __name__ == '__main__':
    unittest.main()
