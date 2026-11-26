"""Regression for formerly Nz-times-too-large reactor mean temperatures."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from openpyxl import load_workbook

from src.postprocessing.repair_simulation_history import repair_saved_history
from src.workflows.transient_simulation import _traces


class TestTemperatureMeans(unittest.TestCase):
    def setUp(self):
        self.nz = 8
        self.edges = np.array([0.0, 0.002, 0.006, 0.0125])  # strongly nonuniform radius
        self.nr = len(self.edges) - 1
        self.times = np.array([0.0, .5, 1.0])
        self.tg = np.full((3, self.nz, self.nr), 550.0)
        self.ts = np.full((3, self.nz, self.nr), 550.0)
        self.tg[1, :, :] = 554.0
        self.ts[1, :, :] = 556.0
        self.tg[2] += np.arange(self.nr)[None, :] * 3.0
        self.ts[2] += np.arange(self.nz)[:, None] * 0.5

    def test_3d_trace_means_are_real_means_not_axial_sums(self):
        model = SimpleNamespace(
            radial_grid=SimpleNamespace(edges=self.edges),
            inputs=SimpleNamespace(geometry=SimpleNamespace(length_m=2.0, bed_porosity=.4)),
        )
        result = SimpleNamespace(
            t_s=self.times, temperature_K=self.tg, solid_temperature_K=self.ts,
            concentration_mol_m3={'CO2':np.ones_like(self.tg)},
            z_m=np.linspace(.125,1.875,self.nz),
            r_m=(self.edges[:-1]+self.edges[1:])/2,
        )
        traces = _traces(model,result)
        self.assertAlmostEqual(traces['Tg_mean_K'][0],550.0)
        self.assertAlmostEqual(traces['Ts_mean_K'][0],550.0)
        self.assertAlmostEqual(traces['Tg_mean_K'][1],554.0)
        self.assertAlmostEqual(traces['Ts_mean_K'][1],556.0)
        areas = np.diff(self.edges**2)
        expected_tg = float(np.sum(self.tg[2]*areas[None, :])/(self.nz*np.sum(areas)))
        expected_ts = float(np.sum(self.ts[2]*areas[None, :])/(self.nz*np.sum(areas)))
        self.assertAlmostEqual(traces['Tg_mean_K'][2],expected_tg)
        self.assertAlmostEqual(traces['Ts_mean_K'][2],expected_ts)
        # CO2 inventory must still contain contributions from all 8 axial cells.
        self.assertAlmostEqual(traces['CO2_inventory_mol'][0],
                               .4*np.pi*self.edges[-1]**2*2.0)

    def test_offline_repair_updates_npz_xlsx_without_reintegrating(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'transient_reactor.npz'
            arrays={
                'time_s':self.times,
                'r_edges_m':self.edges,
                'z_m':np.linspace(.125,1.875,self.nz),
                'r_m':(self.edges[:-1]+self.edges[1:])/2,
                'Tg_history_K':self.tg,
                'Ts_history_K':self.ts,
                'Tg_mean_K':np.full(3, 4400.0),
                'Ts_mean_K':np.full(3, 4400.0),
                'Tg_max_K':np.max(self.tg,axis=(1,2)),
                'Ts_max_K':np.max(self.ts,axis=(1,2)),
                'CO2_inventory_mol':np.array([.1,.1,.1]),
            }
            np.savez_compressed(p,**arrays)
            # Exercise archiving an existing legacy CSV without producing a new one.
            legacy_csv=p.with_name('transient_reactor_history.csv')
            legacy_csv.write_text('old,user,values\n1,2,3\n',encoding='utf8')
            output=repair_saved_history(p,excel=True,plots=False)
            self.assertTrue(output['xlsx'].is_file())
            self.assertFalse(legacy_csv.exists())
            self.assertEqual((p.parent/'legacy_csv'/legacy_csv.name).read_text(encoding='utf8'),
                             'old,user,values\n1,2,3\n')
            self.assertTrue(p.with_name(p.name+'.before_mean_fix.bak').is_file())
            with np.load(p,allow_pickle=False) as repaired:
                self.assertAlmostEqual(repaired['Tg_mean_K'][0],550.0)
                self.assertAlmostEqual(repaired['Ts_mean_K'][0],550.0)
                np.testing.assert_array_equal(repaired['Tg_history_K'],self.tg)
                np.testing.assert_array_equal(repaired['Ts_history_K'],self.ts)
            # Idempotence: second run yields the same correct temperatures.
            repair_saved_history(p,excel=True,plots=False)
            wb = load_workbook(p.with_name('transient_reactor_history.xlsx'),read_only=True,data_only=True)
            ws = wb['Simulation History']
            headers = [cell.value for cell in ws[1]]
            self.assertAlmostEqual(ws.cell(2,headers.index('Tg_mean_K')+1).value,550.)
            self.assertAlmostEqual(ws.cell(2,headers.index('Ts_mean_K')+1).value,550.)
            wb.close()
            with np.load(p,allow_pickle=False) as repaired:
                self.assertAlmostEqual(repaired['Tg_mean_K'][0],550.0)


if __name__=='__main__':
    unittest.main()
