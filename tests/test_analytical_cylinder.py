"""Analytical and production-operator checks for the Stage 10K cylinder test."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import j0, j1

from verification.legacy.run_transient_stage10k import (
    AnalyticalCylinder, eigenvalues_robin, isolated_production_radial_rhs,
    make_production_operator, parse_grids, production_matrix, run_stage10k,
    solve_radial_only, weighted_errors,
)


class Stage10KTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op = make_production_operator(6)
        cls.exact = AnalyticalCylinder(
            radius=cls.op.r_edges[-1], k=cls.op.lr,
            rho_cp=cls.op.solid_rho_cp, h=cls.op.hwall,
            initial_temperature=550., coolant_temperature=cls.op.twall,
            time_s=.1)

    def test_bessel_roots_satisfy_robin_eigencondition(self):
        for bi in (0.25, 2., 7.95454545, 20.):
            roots = eigenvalues_robin(bi, 80)
            self.assertTrue(np.all(np.diff(roots) > 0))
            residual = roots * j1(roots) - bi * j0(roots)
            self.assertLess(np.max(np.abs(residual)), 1e-10)

    def test_analytical_series_satisfies_wall_robin(self):
        ref = self.exact
        slope_flux = ((ref.initial_temperature - ref.coolant_temperature)
                      * ref.k / ref.radius
                      * np.sum(ref.amplitudes * ref.mu * j1(ref.mu)))
        self.assertAlmostEqual(slope_flux, ref.outward_wall_flux, delta=1e-8)

    def test_exact_annular_means_vs_numerical_quadrature(self):
        ref = self.exact
        edges = np.linspace(0, ref.radius, 5)
        means = ref.annular_means(edges)
        for i in range(4):
            ri, ro = edges[i:i + 2]
            integral = quad(lambda r: r * ref.temperature(np.array([r]))[0],
                            ri, ro, epsabs=1e-10)[0]
            expected = 2 * integral / (ro**2 - ri**2)
            self.assertAlmostEqual(means[i], expected, delta=1e-8)

    def test_production_robin_series_resistance(self):
        op = self.op
        expected = 1. / (1. / op.hwall + op.dr / (2. * op.lr))
        self.assertAlmostEqual(op.wall_h_eff, expected, places=12)
        self.assertAlmostEqual(op.wall_av,
                               2*op.r_edges[-1]/(op.r_edges[-1]**2-op.r_edges[-2]**2),
                               places=12)

    def test_matrix_is_exact_production_operator(self):
        op = self.op
        matrix = production_matrix(op)
        theta = np.linspace(2., 8., op.nr)
        np.testing.assert_allclose(matrix @ theta,
                                   isolated_production_radial_rhs(op, theta),
                                   rtol=1e-13, atol=1e-12)
        self.assertTrue(np.all(np.real(np.linalg.eigvals(matrix.toarray())) < 0))

    def test_fvm_energy_balance_and_convergence(self):
        ref = self.exact
        errors = []
        flux_errors = []
        for nr in (6, 16, 32, 64, 96):
            op = self.op if nr == 6 else make_production_operator(nr)
            sol, matrix = solve_radial_only(op, initial_temperature=550., time_s=.1)
            err = weighted_errors(sol, ref.annular_means(op.r_edges), op.r_edges)
            errors.append(err["L2_K"])
            q_out = op.wall_h_eff * (sol[-1]-op.twall)
            flux_errors.append(abs(q_out-ref.outward_wall_flux)/ref.outward_wall_flux)
            area = np.pi*np.diff(op.r_edges**2)
            rate = op.solid_rho_cp*np.dot(area, matrix @ (sol-op.twall))
            wall_rate = 2*np.pi*op.r_edges[-1]*q_out
            self.assertAlmostEqual(rate+wall_rate, 0., delta=1e-9)
        self.assertTrue(all(a > b for a,b in zip(errors, errors[1:])))
        self.assertTrue(all(a > b for a,b in zip(flux_errors, flux_errors[1:])))
        self.assertLess(errors[-1], .03)
        self.assertLess(flux_errors[-1], .003)

    def test_invalid_grids_and_time(self):
        with self.assertRaises(ValueError):
            parse_grids("6,4,10")
        with self.assertRaises(ValueError):
            parse_grids("4,8")
        with self.assertRaises(ValueError):
            AnalyticalCylinder(radius=.01,k=.55,rho_cp=3.6e5,h=350.,
                               initial_temperature=550.,coolant_temperature=500.,time_s=0)

    def test_end_to_end_files(self):
        with tempfile.TemporaryDirectory(prefix="stage10k_test_") as temp:
            report = run_stage10k(grids="4,10,32", time_s=.1, modes=180,
                                  output_dir=temp, plots=True)
            self.assertEqual([row["Nr"] for row in report["results"]], [4, 10, 32])
            self.assertLess(report["series_truncation_error_check_K"], 1e-7)
            self.assertLess(report["results"][-1]["L2_K"], report["results"][0]["L2_K"])
            files = list(Path(temp).iterdir())
            self.assertEqual(len([f for f in files if f.suffix == ".png"]), 2)
            self.assertEqual(len([f for f in files if f.suffix == ".json"]), 1)
            self.assertEqual(len([f for f in files if f.suffix == ".csv"]), 1)


if __name__ == "__main__":
    unittest.main()
