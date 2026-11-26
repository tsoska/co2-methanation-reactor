"""Regression that user-facing physical JSON settings really reach the solver."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.workflows.reactor_factory import build_reactor, options_from_config
from src.workflows.transient_simulation import read_config, run_simulation
from src.postprocessing.transient_report import _build_model


class TestConfigurablePhysics(unittest.TestCase):
    def _cfg(self, name='configs/smoke.json'):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'cfg.json'
            p.write_text(Path(name).read_text(encoding='utf8'),encoding='utf8')
            return read_config(p)

    def test_old_config_has_exact_historical_physical_defaults(self):
        cfg=self._cfg()
        self.assertEqual(cfg['cooling']['temperature_K'],500)
        self.assertEqual(cfg['cooling']['wall_heat_transfer_W_m2_K'],350)
        self.assertEqual(cfg['feed']['temperature_K'],550)
        self.assertEqual(cfg['reactor']['length_m'],2)
        self.assertEqual(cfg['feed']['mole_fractions']['H2'],0.78)
        a=build_reactor(**options_from_config(cfg))
        b=build_reactor(grid=2,nz=2,nr=2,nr_pellet=4,film=False,
                        fast_kinetics=True,fast_jacobian=True,warm_start=True,
                        inlet_flow_mode='fixed_molar_flow',
                        t_end_s=0.0002,n_time_outputs=3,max_step_s=None,
                        time_rtol=1e-5,time_atol=1e-7)
        self.assertEqual(a.inputs.heat_transfer,b.inputs.heat_transfer)
        self.assertEqual(a.inputs.inlet,b.inputs.inlet)
        self.assertEqual(a.inputs.geometry,b.inputs.geometry)
        self.assertEqual(a.inputs.kinetics,b.inputs.kinetics)

    def test_physical_values_and_report_reconstruction(self):
        c=self._cfg()
        c['cooling']['temperature_K']=480.0
        c['cooling']['wall_heat_transfer_W_m2_K']=420.0
        c['reactor']['length_m']=1.0
        c['reactor']['diameter_m']=0.03
        c['reactor']['bed_porosity']=0.4
        c['reactor']['particle_diameter_m']=0.003
        c['feed']['pressure_bar']=18.0
        c['feed']['temperature_K']=560.0
        c['feed']['total_molar_flow_mol_s']=0.15
        c['feed']['mole_fractions']={'CO2':.18,'H2':.8,'CH4':0.,'H2O':0.,'N2':.02}
        c['thermal']['initial_solid_temperature_K']=555.0
        c['thermal']['gas_solid_heat_transfer_W_m3_K']=110000.0
        c['pellet']['effective_diffusivity_m2_s']=2e-7
        c['pellet']['gas_solid_mass_transfer_m_s']=.003
        c['kinetics']['k0_mol_per_m3_s_atm_order']=20000.
        c['kinetics']['activation_energy_J_mol']=68000.
        c['kinetics']['reaction_order']=.17
        c['kinetics']['catalyst_density_kg_m3']=1200.
        c['kinetics']['reversible']=False
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'cfg.json'
            p.write_text(json.dumps(c),encoding='utf8')
            c=read_config(p)
        for model in (build_reactor(**options_from_config(c)),_build_model(c)):
            self.assertEqual(model.inputs.heat_transfer.wall_temperature_K,480)
            self.assertEqual(model.inputs.heat_transfer.wall_heat_transfer_W_per_m2_K,420)
            self.assertEqual(model.inputs.geometry.length_m,1)
            self.assertEqual(model.inputs.geometry.diameter_m,0.03)
            self.assertEqual(model.inputs.geometry.particle_diameter_m,0.003)
            self.assertEqual(model.inputs.inlet.temperature_K,560)
            self.assertEqual(model.inputs.inlet.pressure_Pa,1.8e6)
            self.assertEqual(model.inputs.inlet.mole_fractions['H2'],.8)
            self.assertEqual(model.inputs.kinetics.activation_energy_J_per_mol,68000)
            self.assertFalse(model.inputs.kinetics.reversible)
            self.assertEqual(model.inputs.grid.initial_solid_temperature_K,555)
            self.assertEqual(model.inputs.grid.pellet_effective_diffusivity_m2_s,2e-7)
            self.assertEqual(model.inputs.grid.gas_solid_heat_transfer_W_m3_K,110000)

    def test_wrong_parameters_fail_fast(self):
        invalid=[
            ('cooling','temperature_K',0),
            ('cooling','wall_heat_transfer_W_m2_K',-1),
            ('reactor','bed_porosity',1.0),
            ('reactor','particle_diameter_m',.025),
            ('feed','pressure_bar',0),
            ('pellet','effective_diffusivity_m2_s',0),
            ('thermal','initial_solid_temperature_K',0),
            ('kinetics','reversible','yes'),
        ]
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'bad.json'
            for sec,key,val in invalid:
                c=self._cfg();c[sec][key]=val
                p.write_text(json.dumps(c),encoding='utf8')
                with self.subTest(sec=sec,key=key),self.assertRaises(ValueError):
                    read_config(p)
            c=self._cfg();c['feed']['mole_fractions']['CO2']=.40
            p.write_text(json.dumps(c))
            with self.assertRaisesRegex(ValueError,'sum to 1'):
                read_config(p)
            c=self._cfg();c['cooling']['temperatur_K']=470
            p.write_text(json.dumps(c))
            with self.assertRaisesRegex(ValueError,'Unknown'):
                read_config(p)

    def test_coolant_change_changes_calculated_wall_flux(self):
        # Test physics effect without expensive 5 s reacting BDF integration.
        from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
        a=self._cfg();b=copy.deepcopy(a)
        b['cooling']['temperature_K']=450.
        m1=build_reactor(**options_from_config(a));m2=build_reactor(**options_from_config(b))
        op1=TwoTemperatureErgunEOSSpatialRHS(m1)
        op2=TwoTemperatureErgunEOSSpatialRHS(m2)
        self.assertEqual(op1.twall,500)
        self.assertEqual(op2.twall,450)
        self.assertAlmostEqual(op1.wall_h_eff,op2.wall_h_eff)
        self.assertNotEqual(op1.twall,op2.twall)

    def test_new_conditions_preserved_in_simulation_metadata(self):
        c=self._cfg()
        c['cooling']['temperature_K']=490.
        with tempfile.TemporaryDirectory() as temp:
            c['output']['directory']=str(Path(temp)/'run')
            c['output']['basename']='sample'
            summary=run_simulation(c,with_plots=False,make_report=False)
            saved=json.loads((Path(temp)/'run'/'sample.json').read_text(encoding='utf8'))
            self.assertEqual(summary['configuration']['cooling']['temperature_K'],490.)
            self.assertEqual(saved['configuration']['cooling']['temperature_K'],490.)


if __name__ == '__main__':
    unittest.main()
