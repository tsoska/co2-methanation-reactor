"""Compatibility of pellet effectiveness and donor-side interface enthalpy allocation."""
from __future__ import annotations
import unittest
import numpy as np
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot

class Pellet82CompatTests(unittest.TestCase):
    def test_pellet_film_donor_enthalpy_conservation(self):
        cfg=FullChemistry2DConfig.from_flat(
            solver_type='transient_mol',algorithm_mode='normal',Nz=5,Nr=3,
            radial_discretization='fvm',flow_model='ergun_eos',energy_model='two_temperature',
            reaction_enabled=True,reaction_energy_split='donor_enthalpy',
            mass_transfer_model='film',gas_solid_mass_transfer_m_s=0.002,
            pellet_model='spherical_first_order',pellet_effective_diffusivity_m2_s=1e-7)
        model=FullChemistry2DReactorModel.from_reactor_params(
            MethanationReactorParams(Ftot0=0.2,T_cool=500.0,h_wall=350.0),2.0,0.025,config_2d=cfg)
        op=TwoTemperatureErgunEOSSpatialRHS(model)
        c,tg,ts=op.initial_two_temperature_fields()
        a=audit_two_temperature_snapshot(op,c,tg,ts)
        self.assertLess(np.max(np.abs(a.species_balance_rate_error_mol_s)),1e-10)
        self.assertLess(abs(a.total_energy_balance_rate_error_W),1e-8)
        self.assertLess(np.max(np.abs(op.last_pressure_identity_residual_W_m3)),1e-6)
        self.assertIsNotNone(op.last_pellet_result)
        self.assertIsNotNone(op.last_film_result)
        self.assertGreater(np.min(op.last_pellet_result.effectiveness),0.0)

    def test_stage82_options_preserved(self):
        cfg=FullChemistry2DConfig.from_flat(
            solver_type='transient_mol',algorithm_mode='normal',Nz=5,Nr=3,
            flow_model='ergun_eos',energy_model='two_temperature',
            reaction_energy_split='donor_enthalpy',pellet_model='none')
        model=FullChemistry2DReactorModel.from_reactor_params(
            MethanationReactorParams(Ftot0=0.2),2.0,0.025,config_2d=cfg)
        op=TwoTemperatureErgunEOSSpatialRHS(model)
        self.assertEqual(op.reaction_energy_split,'donor_enthalpy')
        self.assertIsNone(op.pellet)

if __name__=='__main__': unittest.main()
