"""Real file-based regression for safe offline reuse and long-run restartability."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.workflows.configured_convergence import prepare_study, run_configured_study
from src.workflows.transient_simulation import run_simulation, read_config


class TestLongTimeReuse(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        cfg = read_config('configs/smoke.json')
        cfg['output'] = {'directory': str(self.folder / 'baseline'),
                         'basename': 'transient_reactor'}
        self.base_path = self.folder / 'baseline.json'
        self.base_path.write_text(json.dumps(cfg), encoding='utf-8')
        self.cfg = cfg
        self.original = self.folder / 'baseline' / 'transient_reactor.npz'
        study = {
            'base_config': 'baseline.json',
            'study': {'parameter': 'reactor.Nz', 'values': [2, 3]},
            'reuse_simulation': str(self.original),
            'output': {'directory': str(self.folder / 'study'), 'basename': 'convergence'},
        }
        self.study_path = self.folder / 'study.json'
        self.study_path.write_text(json.dumps(study), encoding='utf-8')

    def test_reuse_saved_run_and_resume_case_without_repeating_bdf(self):
        run_simulation(self.cfg, with_plots=False, make_report=False)
        # Only the 3x2 case should actually call the BDF solver.
        from src.workflows.configured_convergence import _run as original_run
        with patch('src.workflows.configured_convergence._run', wraps=original_run) as runner:
            study = run_configured_study(self.study_path, plots=False)
            self.assertEqual(runner.call_count, 1)
        self.assertEqual(study['runs']['case_000']['source'], 'reused_saved_simulation')
        self.assertEqual(study['runs']['case_001']['source'], 'new_BDF_run')
        self.assertAlmostEqual(study['runs']['case_000']['endpoint']['Ts_max_K'],
                               550.002,places=2)
        self.assertTrue((self.folder/'study'/'cases'/'case_001.npz').is_file())
        self.assertTrue((self.folder/'study'/'cases'/'case_001.json').is_file())
        with patch('src.workflows.configured_convergence._run') as should_not_run:
            repeated = run_configured_study(self.study_path, plots=False)
            should_not_run.assert_not_called()
        self.assertEqual(repeated['runs']['case_001']['source'], 'reused_checkpoint')
        self.assertEqual(repeated['runs']['case_000']['source'], 'reused_saved_simulation')
        with np.load(self.folder/'study'/'convergence.npz') as stored:
            self.assertEqual(stored['case_000_Ts_final_K'].shape, (2, 2))
            self.assertEqual(stored['case_001_Ts_final_K'].shape, (3, 2))

    def test_refuse_mismatched_physical_settings_before_starting_bdf(self):
        run_simulation(self.cfg, with_plots=False, make_report=False)
        damaged = deepcopy(self.cfg)
        damaged['cooling']['temperature_K'] = 480.0
        self.base_path.write_text(json.dumps(damaged), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'does not match exactly one'):
            prepare_study(self.study_path)
        self.assertFalse((self.folder/'study').exists())

    def test_reject_missing_original_metadata(self):
        run_simulation(self.cfg, with_plots=False, make_report=False)
        self.original.with_suffix('.json').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'companion metadata JSON'):
            prepare_study(self.study_path)

    def test_reject_incorrect_npz_mesh(self):
        run_simulation(self.cfg, with_plots=False, make_report=False)
        with np.load(self.original) as src:
            arrays = {k: src[k].copy() for k in src.files}
        arrays['Ts_history_K'] = arrays['Ts_history_K'][:, :, :-1]
        np.savez_compressed(self.original, **arrays)
        with self.assertRaisesRegex(ValueError, 'shape'):
            prepare_study(self.study_path)


if __name__ == '__main__':
    unittest.main()
