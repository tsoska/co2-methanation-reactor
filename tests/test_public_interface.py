"""Regression for the consolidated user-facing implementation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from verification.legacy.run_transient_stage10b import build as historical_build
from src.workflows.reactor_factory import build_reactor
from src.workflows.transient_simulation import read_config, run_simulation
from src.workflows.convergence_study import run_stage10i
from verification.axial_restriction import run_stage10o


class TestPublicInterface(unittest.TestCase):
    def test_production_builder_regresses_against_original(self):
        options=dict(grid=2,nz=2,nr=2,nr_pellet=4,film=False,
                     fast_kinetics=True,fast_jacobian=True,warm_start=True,
                     radial_stretch_power=1.0,inlet_flow_mode='fixed_molar_flow',
                     t_end_s=.0002,n_time_outputs=3,max_step_s=None,
                     time_rtol=1e-5,time_atol=1e-7)
        original=historical_build(**options)
        consolidated=build_reactor(**options)
        a=original.solve();b=consolidated.solve()
        np.testing.assert_array_equal(a.t_s,b.t_s)
        np.testing.assert_allclose(a.temperature_K,b.temperature_K,rtol=0,atol=1e-11)
        np.testing.assert_allclose(a.solid_temperature_K,b.solid_temperature_K,rtol=0,atol=1e-11)
        for species in consolidated.species_order:
            np.testing.assert_allclose(a.concentration_mol_m3[species],
                                       b.concentration_mol_m3[species],rtol=0,atol=1e-11)

    def test_smoke_config_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=json.loads(Path('configs/smoke.json').read_text())
            cfg['output']['directory']=str(Path(tmp)/'simulation')
            result=run_simulation(cfg,with_plots=False)
            prefix=Path(tmp)/'simulation'/'transient_smoke'
            self.assertEqual(result['solver']['method'],'BDF')
            self.assertLess(abs(result['endpoint']['CO2_balance_defect_mol_s']),1e-11)
            self.assertLess(result['endpoint']['energy_budget_defect_W'],1e-7)
            self.assertTrue(prefix.with_suffix('.json').exists())
            with np.load(prefix.with_suffix('.npz'),allow_pickle=False) as data:
                self.assertEqual(data['Ts_history_K'].shape,(3,2,2))
                self.assertEqual(data['r_edges_m'].shape,(3,))
                self.assertAlmostEqual(float(data['Ts_max_K'][-1]),
                                       result['endpoint']['Ts_max_K'],places=9)
                self.assertAlmostEqual(float(data['Tg_mean_K'][0]), 550.0, places=8)
                self.assertAlmostEqual(float(data['Ts_mean_K'][0]), 550.0, places=8)
                self.assertTrue(np.all(data['Tg_mean_K'] <= data['Tg_max_K']+1e-9))
                self.assertTrue(np.all(data['Ts_mean_K'] <= data['Ts_max_K']+1e-9))
            self.assertFalse(Path(str(prefix)+'_history.csv').exists())
            book = load_workbook(str(prefix)+'_history.xlsx', read_only=True, data_only=True)
            sheet = book['Simulation History']
            labels = [x.value for x in sheet[1]]
            self.assertEqual(sheet.cell(2, labels.index('Tg_mean_K')+1).value,550.0)
            self.assertEqual(sheet.cell(2, labels.index('Ts_mean_K')+1).value,550.0)
            self.assertIsInstance(sheet.cell(3, labels.index('time_s')+1).value,(int,float))
            book.close()
            report_book = load_workbook(prefix.parent/'report'/'reactor_report.xlsx',read_only=True,data_only=True)
            self.assertNotIn('Time History',report_book.sheetnames)
            self.assertIn('Final Cells',report_book.sheetnames)
            self.assertIn('Kinetic Samples',report_book.sheetnames)
            self.assertIn('Final Axial',report_book.sheetnames)
            self.assertIn('Final Radial',report_book.sheetnames)
            self.assertIn('Energy Audits',report_book.sheetnames)
            self.assertFalse((prefix.parent/'report'/'time_history.csv').exists())
            report_book.close()


    def test_validation_rejects_bad_config(self):
        cfg=json.loads(Path('configs/smoke.json').read_text())
        cfg['reactor']['Nz']=1
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.json';p.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,'Nz'):
                read_config(p)

    def test_new_study_and_new_axial_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'study'
            study=run_stage10i(reactor_grids='2x2,3x2', pellet_shells='4',
                               studies='reactor', film=False,t_end=.0002,outputs=3,
                               output_dir=target,plots=False)
            self.assertEqual(len(study['runs']),2)
            files=list(target.glob('convergence_*.npz'))
            self.assertEqual(len(files),1)
            self.assertEqual(len(list(target.glob('convergence_*.xlsx'))), 1)
            out=run_stage10o(inputs=[files[0]],nr=2,plots=False,
                             output_dir=Path(tmp)/'axial')
            self.assertEqual(len(out['consecutive_comparisons']),1)


if __name__=='__main__':
    unittest.main()
