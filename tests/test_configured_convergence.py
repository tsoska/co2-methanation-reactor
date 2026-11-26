"""Regression tests for the unified configuration-driven convergence workflow."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.workflows.configured_convergence import prepare_study, run_configured_study
from src.workflows.transient_simulation import read_config
from verification.axial_restriction import run_stage10o
from verification.radial_restriction import run_stage10m


class TestConfiguredConvergence(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = json.loads(Path('configs/smoke.json').read_text(encoding='utf-8'))
        self.base['cooling'] = {'temperature_K': 480.0, 'wall_heat_transfer_W_m2_K': 420.0}
        self.base['reactor'].update({'length_m': 1.5, 'diameter_m': 0.03})
        self.base['feed'] = {'pressure_bar': 18., 'temperature_K': 560.,
                             'total_molar_flow_mol_s': 0.15,
                             'mole_fractions': {'CO2': 0.18, 'H2': 0.8, 'CH4': 0.,
                                                'H2O': 0., 'N2': 0.02}}
        self.base_path = self.root/'base.json'
        self.base_path.write_text(json.dumps(self.base),encoding='utf-8')

    def study(self, parameter, values, name='study'):
        p = self.root/f'{name}.json'
        p.write_text(json.dumps({
            'base_config': 'base.json',
            'study': {'parameter': parameter, 'values': values},
            'output': {'directory': str(self.root/name), 'basename': 'convergence'},
        }),encoding='utf-8')
        return p

    def test_prepare_varies_only_one_parameter_and_keeps_original(self):
        p=self.study('reactor.Nz',[2,3,4])
        before=self.base_path.read_bytes()
        prepared=prepare_study(p)
        self.assertEqual(prepared['base']['cooling']['temperature_K'],480.)
        for i,cfg in enumerate(prepared['cases']):
            self.assertEqual(cfg['reactor']['Nz'],i+2)
            self.assertEqual(cfg['reactor']['Nr'],2)
            self.assertEqual(cfg['feed']['pressure_bar'],18.)
            compare=deepcopy(cfg)
            compare['reactor']['Nz']=2
            self.assertEqual(compare,prepared['base'])
        self.assertEqual(before,self.base_path.read_bytes())
        self.assertEqual(prepared['base'],read_config(self.base_path))

    def test_invalid_levels_or_bad_paths_rejected_before_simulation(self):
        for key,values in [('reactor.Nz',[4,4]),('reactor.Nr',[3,2]),
                           ('pellet.shells',[1,3]),('time.tolerance_factor',[1,.5,.7]),
                           ('cooling.temperature_K',[480,490])]:
            with self.subTest(parameter=key,values=values):
                p=self.study(key,values)
                with self.assertRaises(ValueError):
                    prepare_study(p)
        p=self.study('reactor.Nz',[2,3]);p.unlink()
        p.write_text(json.dumps({'base_config':'missing.json','study':
            {'parameter':'reactor.Nz','values':[2,3]},'output':
            {'directory':str(self.root/'bad'),'basename':'convergence'}}))
        with self.assertRaises(FileNotFoundError):
            prepare_study(p)
        self.assertFalse((self.root/'bad').exists())

    def test_axial_run_outputs_and_offline_analysis(self):
        p=self.study('reactor.Nz',[2,3])
        metadata=run_configured_study(p,plots=False)
        self.assertEqual(metadata['workflow'],'configured_convergence_v1')
        self.assertEqual(metadata['variation']['parameter'],'reactor.Nz')
        self.assertEqual(len(metadata['runs']),2)
        for run in metadata['runs'].values():
            self.assertEqual(run['configuration']['cooling']['temperature_K'],480.)
            self.assertEqual(run['configuration']['feed']['temperature_K'],560.)
            self.assertEqual(run['Nr'],2)
            self.assertLess(run['endpoint']['species_budget_max_defect_mol_s'],1e-10)
            self.assertLess(run['endpoint']['energy_budget_defect_W'],1e-7)
        root=self.root/'study'
        for ext in ['.npz','.json','.xlsx']:
            self.assertTrue((root/('convergence'+ext)).exists(),ext)
        self.assertFalse((root/'convergence.csv').exists())
        self.assertEqual(metadata['studies']['reactor']['levels'][-1]['difference_to_finest'],None)
        with np.load(root/'convergence.npz',allow_pickle=False) as arrays:
            self.assertEqual(arrays['case_001_Ts_final_K'].shape,(3,2))
            self.assertEqual(arrays['case_000_r_edges_m'].shape,(3,))
        # Existing conservative FV analysis must still read the new NPZ/JSON.
        out=run_stage10o(inputs=[root/'convergence.npz'],nr=2,
                         output_dir=self.root/'axial_analysis',plots=False)
        self.assertEqual(len(out['consecutive_comparisons']),1)
        # XLSX consists of real numeric data, not a Greek-locale CSV conversion.
        from openpyxl import load_workbook
        wb = load_workbook(root/'convergence.xlsx',read_only=True,data_only=True)
        try:
            self.assertEqual(wb.sheetnames,['Convergence','Base Configuration'])
            sh=wb['Convergence']
            header=[cell.value for cell in sh[1]]
            self.assertEqual(sh.cell(2,header.index('Nz')+1).value,2)
            self.assertIsInstance(sh.cell(2,header.index('Ts_max_K')+1).value,(int,float))
        finally:
            wb.close()

    def test_radial_pellet_and_time_preparation(self):
        for param,vals in [('reactor.Nr',[2,3]),('pellet.shells',[4,6]),
                           ('time.tolerance_factor',[1.,.3])]:
            with self.subTest(param=param):
                prep=prepare_study(self.study(param,vals))
                self.assertEqual(prep['base']['feed'],prep['cases'][1]['feed'])
                self.assertEqual(prep['base']['cooling'],prep['cases'][1]['cooling'])
                if param=='time.tolerance_factor':
                    self.assertAlmostEqual(prep['cases'][1]['time']['rtol'],3e-6)
                    self.assertAlmostEqual(prep['cases'][1]['time']['atol'],3e-8)

    def test_pellet_and_time_run_use_same_physics(self):
        for parameter,values in [('pellet.shells',[4,5]),
                                 ('time.tolerance_factor',[1.0,0.5])]:
            with self.subTest(parameter=parameter):
                study_path=self.study(parameter,values,name=('pellet' if parameter.startswith('pellet') else 'time'))
                metadata=run_configured_study(study_path,plots=False)
                self.assertEqual(len(metadata['runs']),2)
                self.assertEqual(metadata['variation']['values'],values)
                self.assertTrue((self.root/('pellet' if parameter.startswith('pellet') else 'time')/'convergence.xlsx').is_file())
                for run in metadata['runs'].values():
                    self.assertEqual(run['configuration']['cooling']['temperature_K'],480.)
                    self.assertEqual(run['configuration']['feed']['pressure_bar'],18.)

    def test_radial_run_compatible_with_existing_restriction(self):
        metadata=run_configured_study(self.study('reactor.Nr',[2,3]),plots=False)
        self.assertEqual([v['Nr'] for v in metadata['runs'].values()],[2,3])
        path=self.root/'study'/'convergence.npz'
        summary=run_stage10m(inputs=[path],output_dir=self.root/'radial_analysis',plots=False)
        self.assertEqual(len(summary['comparisons']),1)


if __name__=='__main__':
    unittest.main()
