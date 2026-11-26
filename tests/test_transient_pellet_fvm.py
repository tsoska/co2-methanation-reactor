"""Stage 10 independent pellet-scale FVM numerical verification."""
import unittest
import numpy as np
from src.models.reactor_2d.solvers.transient._pellet import (
    SphericalPelletEffectiveness, spherical_effectiveness,
)
from src.models.reactor_2d.solvers.transient._pellet_fvm import SphericalPelletFVM
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from verification.legacy.run_transient_stage9 import build


class TestIndependentPelletFVM(unittest.TestCase):
    def test_first_order_sphere_matches_analytical_solution(self):
        phi=2.0
        exact=spherical_effectiveness(phi)
        errs=[]
        for n in (6,12,24):
            solver=SphericalPelletFVM(1e-3,1e-7,[-1,1,0],n)
            result=solver.solve([100,0,10],lambda c:0.4*c[0])
            errs.append(abs(result.effectiveness_factor-exact))
            self.assertLess(result.mass_balance_residual_mol_m3_s,1e-8)
        self.assertTrue(errs[2]<errs[1]<errs[0])
        self.assertLess(errs[-1],8e-4)

    def test_first_order_profiles_obey_sphere_bc(self):
        f=SphericalPelletFVM(1e-3,1e-7,[-1,1,0],16).solve(
            [100,0,10],lambda c:0.4*c[0])
        self.assertLess(f.concentration_mol_m3[0,0],f.concentration_mol_m3[0,-1])
        self.assertGreater(f.concentration_mol_m3[1,0],f.concentration_mol_m3[1,-1])
        np.testing.assert_allclose(f.concentration_mol_m3.sum(axis=0),110.,atol=1e-10)
        self.assertTrue(np.isfinite(f.surface_flux_mol_m2_s).all())

    def test_surface_flux_obeys_integrated_stoichiometry(self):
        radius=1e-3; nu=np.array([-1.,1.,0.])
        f=SphericalPelletFVM(radius,1e-7,nu,12).solve(
            [100,0,10],lambda c:0.4*c[0])
        np.testing.assert_allclose(f.surface_flux_mol_m2_s,
            nu*f.volume_average_rate_mol_m3cat_s*radius/3,
            rtol=1e-8,atol=1e-10)

    def test_no_reaction_and_high_diffusivity(self):
        f0=SphericalPelletFVM(1e-3,1e-7,[-1,1,0],6).solve(
            [50,20,10],lambda c:0.)
        np.testing.assert_allclose(f0.concentration_mol_m3,
            np.broadcast_to(np.array([50.,20.,10.])[:,None],(3,6)),atol=1e-8)
        fast=SphericalPelletFVM(1e-3,1e-4,[-1,1,0],8).solve(
            [100,0,10],lambda c:0.4*c[0])
        self.assertAlmostEqual(fast.effectiveness_factor,1.,delta=5e-4)

    def test_reverse_reaction(self):
        f=SphericalPelletFVM(1e-3,1e-7,[-1,1,0],8).solve(
            [20,80,10],lambda c:-0.1*c[1])
        self.assertLess(f.volume_average_rate_mol_m3cat_s,0.)
        self.assertGreater(f.concentration_mol_m3[0,0],20.)
        self.assertTrue(np.all(f.concentration_mol_m3>=0.))

    def test_real_methanation_kinetics_and_species_budget(self):
        model=build(False,False)
        rhs=TwoTemperatureErgunEOSSpatialRHS(model)
        concentrations,tg,ts=rhs.initial_two_temperature_fields()
        cs=concentrations[:,0,0]
        p=rhs.flow.snapshot(concentrations,tg).axial_pressure_Pa[0]
        intrinsic=SphericalPelletEffectiveness(model,1e-7)
        solver=SphericalPelletFVM(1e-3,1e-7,model.stoichiometric_vector,8)
        out=solver.solve(cs,lambda c:intrinsic.intrinsic_rate(c,550.,p))
        self.assertGreater(out.volume_average_rate_mol_m3cat_s,0.)
        self.assertLess(out.effectiveness_factor,1.)
        self.assertLess(out.mass_balance_residual_mol_m3_s,1e-7)
        self.assertLess(out.max_total_concentration_error_mol_m3,1e-10)
        np.testing.assert_allclose(out.surface_flux_mol_m2_s,
            model.stoichiometric_vector*out.volume_average_rate_mol_m3cat_s*1e-3/3,
            rtol=1e-8,atol=1e-10)

    def test_reject_unphysical_input(self):
        for radius,diff in ((0,1e-7),(1e-3,0),(float('nan'),1e-7)):
            with self.assertRaises(ValueError):
                SphericalPelletFVM(radius,diff,[-1,1,0],8)
        with self.assertRaises(ValueError):
            SphericalPelletFVM(1e-3,1e-7,[-1,1,0],8).solve([-10,100,5],lambda c:0.)


if __name__=='__main__':
    unittest.main()
