from pathlib import Path
import json, math, unittest
ROOT=Path(__file__).resolve().parents[1]
class BenchmarkTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.c=json.loads((ROOT/'configs/bremer2020_screen_64x8_100s.json').read_text())
    cls.m=json.loads((ROOT/'configs/derived_parameters.json').read_text())
  def test_paper_geometry(self):
    self.assertEqual(self.c['reactor']['length_m'],2.5)
    self.assertEqual(self.c['reactor']['diameter_m'],.02)
    self.assertEqual(self.c['reactor']['particle_diameter_m'],.002)
  def test_solid_density_and_feed(self):
    self.assertEqual(self.c['kinetics']['catalyst_density_kg_m3'],2355.2)
    self.assertEqual(self.c['feed']['mole_fractions']['CO2'],.2)
    self.assertAlmostEqual(self.c['feed']['total_molar_flow_mol_s'],0.06297445784,places=9)
  def test_coolant_coefficient_is_not_500(self):
    self.assertLess(self.c['cooling']['wall_heat_transfer_W_m2_K'],600)
    self.assertGreater(self.c['cooling']['wall_heat_transfer_W_m2_K'],500)
    self.assertEqual(self.m['coolant_side_heat_transfer_W_m2K_published'],500)
  def test_native_config_keys(self):
    self.assertEqual(set(self.c['transport']),{'axial_species_diffusivity_m2_s', 'radial_species_diffusivity_m2_s','axial_thermal_conductivity_W_m_K','radial_thermal_conductivity_W_m_K'})
    self.assertEqual(self.c['model'],'pseudohomogeneous_2d_integral_thiele')
  def test_smoke_is_smaller(self):
    s=json.loads((ROOT/'configs/bremer2020_smoke_12x4_1s.json').read_text())
    self.assertEqual(s['reactor']['Nz'],12)
    self.assertEqual(s['time']['t_end_s'],1.)
if __name__=='__main__': unittest.main()
