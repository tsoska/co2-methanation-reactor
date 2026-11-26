"""independent finite-volume budgets and numerical-grid comparisons."""
import unittest

import numpy as np

from verification.legacy.run_transient_stage6 import build_model, compare_fvm_fields, radial_operator_convergence
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._enthalpy_rhs import EnthalpyErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._verification import audit_transient_result


class TestTransientVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=build_model(4,3,rtol=1e-7,atol=1e-9,max_step=.005,t_end=.02,nout=41)
        cls.result=cls.model.solve()
        cls.budget=audit_transient_result(cls.model,cls.result)

    def test_instantaneous_species_balance_telescopes(self):
        b=self.budget
        self.assertLess(b.max_instantaneous_species_rate_defect_mol_s,1e-8)

    def test_instantaneous_energy_balance_telescopes(self):
        b=self.budget
        self.assertLess(b.max_instantaneous_energy_rate_defect_W,1e-4)

    def test_integrated_mass_balance(self):
        b=self.budget
        self.assertLess(float(np.max(np.abs(b.species_balance_defect_mol))),1e-4)

    def test_integrated_energy_balance(self):
        b=self.budget
        self.assertLess(abs(b.energy_balance_defect_J),1.0)

    def test_ergun_weights_never_modify_fvm_geometry(self):
        op=EnthalpyErgunEOSSpatialRHS(self.model,reaction_enabled=True)
        expected=np.diff(op.r_edges**2)
        np.testing.assert_allclose(op.radial_denominator,expected,atol=1e-17,rtol=0)
        self.assertFalse(np.shares_memory(op.flow.weights,op.radial_denominator))
        np.testing.assert_allclose(op.flow.weights,expected/expected.sum(),atol=1e-15)
        # A physical cylindrical annulus, not normalized dimensionless weights.
        volume = np.pi*op.radial_denominator.sum()*op.dz*op.nz
        actual_volume=np.pi*self.model.inputs.geometry.radius_m**2*self.model.inputs.geometry.length_m
        self.assertAlmostEqual(volume,actual_volume,delta=1e-15)

    def test_integrated_balance_defect_decreases_with_denser_output(self):
        fine_model=build_model(4,3,rtol=1e-7,atol=1e-9,max_step=.005,t_end=.02,nout=161)
        fine=audit_transient_result(fine_model,fine_model.solve())
        self.assertLess(fine.energy_balance_relative,self.budget.energy_balance_relative/3)
        self.assertLess(np.max(fine.species_balance_relative),
                        np.max(self.budget.species_balance_relative)/3)

    def test_compare_same_grid_identical_results(self):
        d=compare_fvm_fields(self.result,self.result)
        self.assertLess(d['max_abs_temperature_K'],1e-10)
        self.assertLess(d['max_abs_CO2_mol_m3'],1e-10)
        self.assertLess(d['max_abs_pressure_bar'],1e-10)

    def test_radial_laplacian_converges_second_order(self):
        errors=radial_operator_convergence()
        for coarser,finer in zip(errors,errors[1:]):
            ratio=coarser['relative_rms']/finer['relative_rms']
            self.assertGreater(ratio,3.5)
            self.assertLess(ratio,4.3)

    def test_invalid_audit_mode_rejected(self):
        # An actual inlet step requires one-sided time integration of fluxes.
        conf=FullChemistry2DConfig.from_flat(solver_type='transient_mol',algorithm_mode='normal',
            Nz=4,Nr=3,flow_model='ergun_eos',energy_model='enthalpy',reaction_enabled=True,
            inlet_step_time_s=.01,inlet_step_mole_fractions={'CO2':.1,'H2':.78,'N2':.12})
        new=FullChemistry2DReactorModel.from_reactor_params(
             MethanationReactorParams(Ftot0=.2,T_cool=500.,h_wall=350.),2.,.025,config_2d=conf)
        with self.assertRaisesRegex(ValueError,'does not yet support inlet composition steps'):
            audit_transient_result(new,self.result)


if __name__=='__main__': unittest.main()
