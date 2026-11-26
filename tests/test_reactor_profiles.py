"""Stage 10J regression checks: reconstruction, cylindrical norms, existing data."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from verification.legacy.run_transient_stage10j import (
    _fractions, _load_cases, _uniform_centers, analyze_stage10i,
    cylindrical_reconstructed_norms, reconstruct_field,
)


def _synthetic_case(nz: int, nr: int, function, *, length=2., radius=.1):
    z = (np.arange(nz) + .5) * length / nz
    r = (np.arange(nr) + .5) * radius / nr
    return {"z_m": z, "r_m": r, "geometry": (length, radius),
            "fields": {"Ts": function(z[:, None], r[None, :]) * np.ones((nz, nr))}}


class Stage10JTests(unittest.TestCase):
    def test_linear_field_exactly_reconstructed_across_different_grids(self):
        f = lambda z, r: 550 + 2*z + 3*r
        coarse = _synthetic_case(3, 2, f)
        fine = _synthetic_case(7, 5, f)
        zq = np.linspace(0, 2, 17)
        rq = np.linspace(0, .1, 13)
        values = reconstruct_field(coarse, "Ts", zq, rq)
        np.testing.assert_allclose(values, f(zq[:, None], rq[None, :]), atol=1e-12)
        norms = cylindrical_reconstructed_norms(coarse, fine, "Ts", samples=51)
        self.assertLess(norms["L2"], 1e-12)

    def test_volume_weighted_norm_for_known_constant_offset(self):
        coarse = _synthetic_case(3, 4, lambda z, r: 2.0 + 0*z + 0*r)
        fine = _synthetic_case(6, 8, lambda z, r: 4.5 + 0*z + 0*r)
        for actual in cylindrical_reconstructed_norms(coarse, fine, "Ts").values():
            self.assertAlmostEqual(actual, 2.5, places=11)

    def test_quadratic_radial_weighting_not_cartesian_weighting(self):
        # Difference is exactly r; cylinder norm L2 = R/sqrt(2).
        coarse = _synthetic_case(3, 4, lambda z, r: r + 0*z)
        fine = _synthetic_case(6, 7, lambda z, r: 0*z + 0*r)
        norms = cylindrical_reconstructed_norms(coarse, fine, "Ts", samples=301)
        self.assertAlmostEqual(norms["L2"], .1 / np.sqrt(2), delta=2e-6)

    def test_reject_mismatched_geometry_and_invalid_centres(self):
        a = _synthetic_case(3, 3, lambda z, r: z + r)
        b = _synthetic_case(4, 4, lambda z, r: z + r, radius=.2)
        with self.assertRaisesRegex(ValueError, "different physical"):
            cylindrical_reconstructed_norms(a, b, "Ts")
        with self.assertRaisesRegex(ValueError, "uniform"):
            _uniform_centers(np.array([.5, 1.7]), name="z")
        with self.assertRaisesRegex(ValueError, "fractions"):
            _fractions("0.2,1.2")

    def test_load_existing_stage10i_saved_results(self):
        npz = _pilot_npz()
        metadata, cases = _load_cases(npz, npz.with_suffix(".json"), study="reactor")
        self.assertEqual(metadata["model"], "stage10i_numerical_convergence")
        self.assertEqual([case["label"] for case in cases], ["2x2", "3x3", "4x4"])
        self.assertEqual(cases[0]["fields"]["CO2"].shape, (2, 2))
        np.testing.assert_allclose(cases[0]["geometry"], (2., .0125))

    def test_end_to_end_postprocessing_does_not_change_npz(self):
        npz = _pilot_npz()
        initial_bytes = npz.read_bytes()
        with tempfile.TemporaryDirectory(prefix="stage10j_test_") as temp:
            output = Path(temp)
            report = analyze_stage10i(input_npz=npz, output_dir=output, samples=21,
                                      radial_z_fractions="0.25,0.5",
                                      axial_r_fractions="0.25,0.5")
            self.assertEqual(report["study"], "reactor")
            self.assertLess(report["comparisons"][-1]["Ts_reconstructed_final_L2"], 1e-12)
            self.assertEqual(report["comparisons"][-1]["CO2_FV_step_final_L2"], 0)
            self.assertGreaterEqual(report["comparisons"][0]["Ts_FV_step_peak_over_time_L2"],
                                    report["comparisons"][0]["Ts_FV_step_final_L2"])
            self.assertEqual(len(list(output.glob("*.png"))), 4)
            self.assertEqual(len(list(output.glob("*.csv"))), 1)
            self.assertEqual(len(list(output.glob("*.json"))), 1)
            persisted = json.loads(next(output.glob("*.json")).read_text(encoding="utf-8"))
            self.assertEqual(persisted["reference_case_id"], report["reference_case_id"])
        self.assertEqual(npz.read_bytes(), initial_bytes)


def _pilot_npz():
    directory = Path(__file__).resolve().parents[1] / "results_patch10i_pilot"
    npz = directory / "stage10i_film_fixed_molar_flow_t0p01s.npz"
    if not npz.exists():
        raise unittest.SkipTest("Optional Stage 10I pilot .npz not present; run data tests separately")
    return npz


if __name__ == "__main__":
    unittest.main()
