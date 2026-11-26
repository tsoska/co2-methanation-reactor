"""mixed inlet-molar-flow/outlet-pressure Ergun boundary closure."""
import unittest
import tempfile
from pathlib import Path

import numpy as np

from verification.legacy.run_transient_stage10b import build
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot
from src.models.reactor_2d.solvers.transient.co2_balance import co2_balance_history
from src.models.reactor_2d.solvers.transient.inlet_boundary_audit import boundary_flow_history
from verification.legacy.run_transient_stage10h import run_stage10h


class TestStage10H(unittest.TestCase):
    def test_default_is_unchanged_pressure_boundary(self):
        model = build(grid=2)
        self.assertEqual(model.inputs.grid.transient_mol.inlet_flow_mode, 'fixed_pressure')
        op = TwoTemperatureErgunEOSSpatialRHS(model)
        c, tg, _ = op.initial_two_temperature_fields()
        snap = op.flow.snapshot(c, tg)
        self.assertEqual(snap.inlet_pressure_Pa, op.flow.pin)

    def test_mixed_bc_enforces_molar_feed_and_ergun(self):
        model = build(grid=3, inlet_flow_mode='fixed_molar_flow')
        op = TwoTemperatureErgunEOSSpatialRHS(model)
        c, tg, _ = op.initial_two_temperature_fields()
        snap = op.flow.snapshot(c, tg)
        u0 = float(snap.face_velocity_m_s[0])
        p0 = float(snap.inlet_pressure_Pa)
        self.assertGreater(p0, snap.axial_pressure_Pa[0])
        self.assertGreater(u0, 0.)
        flow = u0*p0/(8.31446261815324*op.flow.temperature_in)*model.inputs.geometry.cross_section_area_m2
        self.assertAlmostEqual(flow, model.inputs.inlet.total_molar_flow_mol_per_s, places=10)

        adv, dax, _ = op._transport_fluxes(c, snap.face_velocity_m_s)
        np.testing.assert_allclose(dax[:,0,:], 0., atol=0.)
        area = np.pi*np.diff(op.r_edges**2)
        boundary_flux = np.sum(adv[:,0,:]*area[None,:],axis=1)
        expected = (model.inputs.inlet.total_molar_flow_mol_per_s
                    * np.array([model.inputs.inlet.normalized_mole_fractions().get(name,0.)
                                for name in model.species_order]))
        np.testing.assert_allclose(boundary_flux, expected, rtol=1e-13, atol=1e-14)
        rho_z = np.sum(c*op.flow.masses[:,None,None]*op.flow.weights[None,None,:],axis=(0,2))
        rho_in = p0*op.flow.molar_mass_in/(8.31446261815324*op.flow.temperature_in)
        rho_face = .5*(rho_in + rho_z[0])
        grad = (p0 - snap.axial_pressure_Pa[0])/(.5*op.dz)
        mu_ratio, _, _ = op.flow.transport.ratios(c, tg)
        a_face = .5 * op.flow.a * (1.0 + mu_ratio[0] @ op.flow.weights)
        ergun = a_face*u0+op.flow.b0*rho_face*u0**2
        self.assertLess(abs(grad-ergun)/max(abs(grad),1.),1e-9)

    def test_transient_fixed_feed_all_times_and_energy(self):
        model = build(grid=2, film=True, warm_start=True, fast_jacobian=True,
                      inlet_flow_mode='fixed_molar_flow',
                      t_end_s=.002, n_time_outputs=6, max_step_s=None)
        result = model.solve()
        b = co2_balance_history(model, result)
        f = boundary_flow_history(model, result)
        prescribed = (model.inputs.inlet.total_molar_flow_mol_per_s
                      *model.inputs.inlet.normalized_mole_fractions()['CO2'])
        np.testing.assert_allclose(b['CO2_inlet_fvm_mol_s'],prescribed,rtol=1e-12,atol=1e-13)
        np.testing.assert_allclose(f['inlet_total_FVM_mol_s'], .2, rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(f['inlet_molar_flow_EOS_mol_s'], .2,rtol=1e-12,atol=1e-12)
        self.assertLess(np.max(np.abs(f['inlet_ergun_half_cell_residual_Pa_m'])),1e-5)
        self.assertEqual(float(np.max(np.abs(f['inlet_axial_diffusion_total_mol_s']))),0.)
        self.assertLess(np.max(np.abs(b['CO2_balance_defect_mol_s'])),1e-10)
        op = TwoTemperatureErgunEOSSpatialRHS(model)
        species = np.stack([result.concentration_mol_m3[name][-1]
                            for name in model.species_order])
        budget = audit_two_temperature_snapshot(op,species,
                                  result.temperature_K[-1],result.solid_temperature_K[-1])
        self.assertLess(abs(budget.total_energy_balance_rate_error_W),1e-6)

    def test_reject_unsupported_combination_and_invalid_name(self):
        with self.assertRaisesRegex(ValueError,'inlet_flow_mode'):
            TwoTemperatureErgunEOSSpatialRHS(build(inlet_flow_mode='invalid'))
        with self.assertRaisesRegex(ValueError,'two_temperature'):
            model = build(inlet_flow_mode='fixed_molar_flow')
            from dataclasses import replace
            cfg = replace(model.inputs.grid.transient_mol,energy_model='legacy')
            nested = replace(model.inputs.grid.solver,transient_mol=cfg)
            model.inputs = replace(model.inputs,grid=replace(model.inputs.grid,solver=nested))
            TwoTemperatureErgunEOSSpatialRHS(model)

    def test_stage10h_comparison_runner_saves_both_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            summary = run_stage10h(grid=2, film=False, t_end=.0002,
                                   outputs=3, audit_samples=1, output_dir=folder,
                                   plots=False)
            fixed = summary['cases']['fixed_molar_flow']
            pressure = summary['cases']['fixed_pressure']
            self.assertLess(fixed['maximum_relative_total_FVM_inlet_deviation'],1e-11)
            self.assertGreater(pressure['maximum_relative_total_FVM_inlet_deviation'],1e-5)
            self.assertLess(fixed['CO2_max_abs_semidiscrete_budget_defect_mol_s'],1e-10)
            self.assertLess(fixed['max_abs_energy_budget_defect_W'],1e-6)
            self.assertEqual(len(list(Path(folder).glob('*.json'))),1)
            self.assertEqual(len(list(Path(folder).glob('*.npz'))),1)


if __name__ == '__main__':
    unittest.main()
