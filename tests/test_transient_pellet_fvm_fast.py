"""fast T/P-cached kinetic law vs full unmodified kinetic evaluator."""
import unittest
import numpy as np
from verification.legacy.run_transient_stage10b import build
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._pellet_fvm_coupled import CoupledNonlinearPelletFVM


class TestFastPelletKinetics(unittest.TestCase):
    @staticmethod
    def setup_cases(film=False):
        model=build(film=film)
        op=TwoTemperatureErgunEOSSpatialRHS(model)
        c,tg,ts=op.initial_two_temperature_fields()
        p=op.flow.snapshot(c,tg).axial_pressure_Pa
        return model,c,ts,p

    def test_rate_matches_legacy_across_surface_compositions(self):
        model,c,ts,p=self.setup_cases()
        new=CoupledNonlinearPelletFVM(model,diffusivity_m2_s=1e-7,n_radial_cells=4,
                                      fast_kinetics=True)
        old=CoupledNonlinearPelletFVM(model,diffusivity_m2_s=1e-7,n_radial_cells=4,
                                      fast_kinetics=False)
        for t in (490.,550.,625.):
            for press in (1e5, 1.5e6, 2e6):
                nr=new._rate_function(t,press)
                lr=old._rate_function(t,press)
                for i in (0,1,2,3):
                    fractions=np.array([0.16+0.005*i,0.7-0.02*i,0.02*i,0.03+0.015*i,0.11-0.02*i])
                    concentration=fractions * press/(8.31446261815324*t)
                    np.testing.assert_allclose(nr(concentration),lr(concentration),atol=1e-11,rtol=3e-13)

    def test_reactor_local_pellets_same_for_film_off_and_on(self):
        for film in (False,True):
            with self.subTest(film=film):
                model,c,ts,p=self.setup_cases(film)
                params=dict(diffusivity_m2_s=1e-7,n_radial_cells=4,
                            mass_transfer_m_s=0.002 if film else None)
                slow=CoupledNonlinearPelletFVM(model,fast_kinetics=False,**params).evaluate(c,ts,p)
                fast=CoupledNonlinearPelletFVM(model,fast_kinetics=True,**params).evaluate(c,ts,p)
                np.testing.assert_allclose(fast.rate_mol_m3_catalyst_s,slow.rate_mol_m3_catalyst_s,
                                           rtol=1e-10,atol=1e-9)
                np.testing.assert_allclose(fast.effectiveness,slow.effectiveness,rtol=1e-10,atol=1e-9)
                np.testing.assert_allclose(fast.surface_concentrations_mol_m3,
                                           slow.surface_concentrations_mol_m3,rtol=1e-10,atol=1e-8)
                self.assertLess(fast.max_species_balance_residual_mol_m3_s,1e-7)
                self.assertLess(fast.max_film_balance_residual_mol_m2_s,1e-8)

    def test_reactor_rhs_initial_derivatives_match(self):
        from src.models.reactor_2d.solvers.transient._two_temperature_state import pack_two_temperature
        fields=[]
        for enabled in (False, True):
            m=build(film=True,fast_kinetics=enabled)
            rhs=TwoTemperatureErgunEOSSpatialRHS(m)
            c,tg,ts=rhs.initial_two_temperature_fields()
            vec=pack_two_temperature(c,tg,ts)
            fields.append(rhs(0.0,vec))
        np.testing.assert_allclose(fields[0],fields[1],rtol=1e-10,atol=1e-9)

    def test_fast_flag_reaches_spatial_rhs(self):
        for fast in (False,True):
            model=build(fast_kinetics=fast)
            op=TwoTemperatureErgunEOSSpatialRHS(model)
            self.assertEqual(op.pellet_fvm.fast_kinetics,fast)


if __name__=='__main__':
    unittest.main()
