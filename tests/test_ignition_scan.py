import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.workflows.ignition_scan import Scan, settling, validate
from src.workflows.pseudohomogeneous_1d import read_config

ROOT=Path(__file__).resolve().parents[1]

class Tests(unittest.TestCase):
 def setUp(self):
  self.spec=json.loads((ROOT/'configs/ignition_scan.json').read_text())
  self.base=read_config(ROOT/'configs/koschany_1d.json')
 def test_settling_all_fields(self):
  d={'time_s':np.linspace(0,25,21),'T_K':np.full((21,2),500.),'C_mol_m3':np.ones((21,5,2))}
  self.assertTrue(settling(d,self.spec)[0])
  d['C_mol_m3'][:,4,1]=np.linspace(0,1,21)
  self.assertFalse(settling(d,self.spec)[0])
 def test_mock_continuation_refinement_resume(self):
  s=copy.deepcopy(self.spec);s.update(coolant_min_K=400.,coolant_max_K=404.,initial_step_K=4.,min_time_s=50.)
  calls=[]
  def fake(cfg,plots,restart,output_dir):
   calls.append(restart);p=Path(output_dir);p.mkdir(parents=True,exist_ok=True)
   t=cfg['cooling']['temperature_K']
   T=np.full((21,2),500.+100*(t>=402))
   d={'time_s':np.linspace(0,25,21),'T_K':T,'C_mol_m3':np.ones((21,5,2)), 'CO2_boundary_deficit':np.full(21,.2 if t<402 else .8)}
   np.savez(p/'reactor_1d.npz',**d);return d,{}
  with tempfile.TemporaryDirectory() as tmp,patch('src.workflows.ignition_scan.run',fake),patch.object(Scan,'report'):
   scan=Scan(self.base,s,tmp);scan.execute()
   self.assertTrue(scan.candidates)
   self.assertTrue(any(r['coolant_K']==401.5 for r in scan.rows))
   n=len(calls);Scan(self.base,s,tmp).execute();self.assertEqual(n,len(calls))
   bad=copy.deepcopy(self.base);bad['feed']['pressure_bar']+=1
   with self.assertRaises(ValueError):Scan(bad,s,tmp)
 def test_invalid(self):
  self.spec['window_s']=100
  with self.assertRaises(ValueError):validate(self.spec)

if __name__=='__main__':unittest.main()
