"""Production report regression checks (tiny reacting model, no slow baseline)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from src.postprocessing.transient_report import create_report
from src.workflows.transient_simulation import run_simulation


class TransientPostprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root=Path(cls._tmp.name)
        cfg=json.loads(Path('configs/smoke.json').read_text(encoding='utf-8'))
        cfg['output']={'directory':str(cls.root/'simulation'),'basename':'transient_test'}
        cls.config=cls.root/'test_config.json'
        cls.config.write_text(json.dumps(cfg),encoding='utf-8')
        run_simulation(cls.config,with_plots=False,make_report=False)
        cls.npz=cls.root/'simulation'/'transient_test.npz'

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_report_offline_is_conservative_and_complete(self):
        folder=self.root/'report_full'
        folder.mkdir(parents=True,exist_ok=True)
        legacy_names=('time_history.csv','sampled_kinetics_and_co2_budget.csv',
                      'final_cells.csv','final_axial_profiles.csv')
        for name in legacy_names:
            (folder/name).write_text('header\n550.0\n',encoding='utf8')
        result=create_report(self.npz,output_dir=folder,plots=True,kinetic_samples=3,audit_samples=3)
        self.assertEqual(result['sampling']['times_in_npz'],3)
        self.assertEqual(result['sampling']['kinetic_time_samples'],3)
        for name in ('REPORT.md','reactor_report.xlsx','report_summary.json',
                     '01_temperature_history.png','02_co2_history.png','03_reaction_rate_samples.png',
                     '04_wall_heat_loss.png','05_final_2d_maps.png',
                     '06_final_axial_profiles.png','07_final_radial_profiles.png'):
            self.assertTrue((folder/name).is_file(),name)
        self.assertAlmostEqual(result['final']['CO2_boundary_deficit'],
            json.loads(self.npz.with_suffix('.json').read_text())['endpoint']['CO2_fvm_boundary_deficit'],places=12)
        self.assertLess(result['wall_robin_final']['discrete_wall_energy_defect_W'],1e-9)
        self.assertLess(max(abs(v['CO2_balance_defect_mol_s']) for v in result['sampled_kinetics_and_co2_balance']),1e-10)
        self.assertLess(max(abs(v['total_energy_balance_defect_W']) for v in result['sampled_energy_audits']),1e-8)
        self.assertLess(abs(result['comparison_to_saved_endpoint']['rate_max_mol_m3cat_s']),1e-6)
        history_book=load_workbook(self.npz.with_name(self.npz.stem+'_history.xlsx'),
                                   read_only=True,data_only=True)
        self.assertEqual(history_book.sheetnames,['Simulation History'])
        hist=history_book['Simulation History']
        hist_titles=[cell.value for cell in hist[1]]
        self.assertEqual(hist.max_row,4)
        self.assertAlmostEqual(hist.cell(2,hist_titles.index('Tg_mean_K')+1).value,550.,places=8)
        self.assertAlmostEqual(hist.cell(2,hist_titles.index('Ts_mean_K')+1).value,550.,places=8)
        self.assertAlmostEqual(hist.cell(4,hist_titles.index('wall_heat_loss_W')+1).value,
                               result['final']['wall_heat_loss_W'],places=8)
        self.assertIsInstance(hist.cell(3,hist_titles.index('time_s')+1).value,(float,int))
        self.assertEqual(hist_titles.count('Tg_mean_K'),1)
        history_book.close()
        book = load_workbook(folder/'reactor_report.xlsx', read_only=True, data_only=True)
        self.assertEqual(set(book.sheetnames),
            {'Summary', 'Final Axial', 'Final Cells', 'Final Radial', 'Kinetic Samples', 'Energy Audits'})
        self.assertNotIn('Time History',book.sheetnames)
        self.assertEqual(book['Final Axial'].max_row,3)
        self.assertEqual(book['Final Radial'].max_row,1+2*2)
        self.assertIsInstance(book['Final Cells']['C2'].value,(float,int))
        self.assertIsInstance(book['Kinetic Samples']['B2'].value,(float,int))
        self.assertIsInstance(book['Energy Audits']['B2'].value,(float,int))
        for legacy in legacy_names:
            self.assertFalse((folder/legacy).exists())
            self.assertEqual((folder/'legacy_csv'/legacy).read_text(encoding='utf8'),
                             'header\n550.0\n')
        self.assertEqual(book['Final Cells'].max_row, 1+4)
        book.close()


    def test_report_without_kinetics_or_plots(self):
        folder=self.root/'report_fast'
        result=create_report(self.npz,output_dir=folder,plots=False,kinetic_samples=0)
        self.assertEqual(result['sampling']['kinetic_time_samples'],0)
        self.assertEqual(result['sampling']['energy_audit_time_samples'],0)
        report_book=load_workbook(folder/'reactor_report.xlsx',read_only=True)
        self.assertNotIn('Kinetic Samples',report_book.sheetnames)
        self.assertNotIn('Energy Audits',report_book.sheetnames)
        report_book.close()
        self.assertFalse((folder/'05_final_2d_maps.png').exists())
        self.assertTrue((folder/'reactor_report.xlsx').is_file())

    def test_bad_npz_shape_is_rejected(self):
        folder=self.root/'invalid'
        folder.mkdir(exist_ok=True)
        with np.load(self.npz,allow_pickle=False) as f:
            arrays={k:f[k] for k in f.files}
        arrays['Ts_history_K']=arrays['Ts_history_K'][:,:,:-1]
        np.savez_compressed(folder/'bad.npz',**arrays)
        (folder/'bad.json').write_bytes(self.npz.with_suffix('.json').read_bytes())
        with self.assertRaisesRegex(ValueError,'shape disagrees'):
            create_report(folder/'bad.npz',output_dir=folder/'report',plots=False)


if __name__=='__main__':
    unittest.main()
