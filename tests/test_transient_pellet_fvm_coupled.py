"""Tests for Stage 10B local gas-film/spherical-FVM interface coupling."""
import unittest
import numpy as np

from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from verification.legacy.run_transient_stage10b import build
from src.models.reactor_2d.solvers.transient._pellet_fvm_coupled import CoupledNonlinearPelletFVM




class TestCoupledPelletFVM(unittest.TestCase):
    def fields(self,model):
        rhs=TwoTemperatureErgunEOSSpatialRHS(model)
        c,tg,ts=rhs.initial_two_temperature_fields()
        p=rhs.flow.snapshot(c,tg).axial_pressure_Pa
        return rhs,c,tg,ts,p

    def test_no_film_matches_stage10a_single_pellet(self):
        model=build(film=False)
        op,c,_,ts,p=self.fields(model)
        out=op.pellet_fvm.evaluate(c,ts,p)
        rate_fn=lambda x:op.pellet_fvm.kinetics.intrinsic_rate(x,550.,p[0])
        direct=op.pellet_fvm.pellet.solve(c[:,0,0],rate_fn)
        self.assertAlmostEqual(out.rate_mol_m3_catalyst_s[0,0],direct.volume_average_rate_mol_m3cat_s,places=8)
        self.assertLess(out.max_species_balance_residual_mol_m3_s,1e-7)
        self.assertTrue(np.all((out.effectiveness>0)&(out.effectiveness<1)))

    def test_film_pellet_balances_match_and_reduce_rate(self):
        model=build(film=True)
        op,c,_,ts,p=self.fields(model)
        out=op.pellet_fvm.evaluate(c,ts,p)
        intrinsic=op.pellet_fvm.kinetics.intrinsic_rate(c[:,0,0],550.,p[0])
        self.assertGreater(intrinsic,out.rate_mol_m3_catalyst_s[0,0])
        self.assertLess(out.max_species_balance_residual_mol_m3_s,1e-7)
        self.assertLess(out.max_film_balance_residual_mol_m2_s,1e-8)
        np.testing.assert_allclose(out.surface_concentrations_mol_m3.sum(axis=0),c.sum(axis=0),atol=1e-9)
        idx=model.species_order.index('CO2')
        self.assertTrue(np.all(out.surface_concentrations_mol_m3[idx]<c[idx]))

    def test_reactor_rhs_stoichiometry_and_energy(self):
        for film in (False,True):
            with self.subTest(film=film):
                model=build(film=film)
                op,c,tg,ts,_=self.fields(model)
                dc,dtg,dts=op.terms_two_temperature(c,tg,ts)
                self.assertTrue(np.isfinite(dc).all())
                self.assertTrue(np.isfinite(dtg).all())
                self.assertTrue(np.isfinite(dts).all())
                out=op.last_pellet_fvm_result
                self.assertIsNotNone(out)
                self.assertLess(out.max_species_balance_residual_mol_m3_s,1e-7)
                np.testing.assert_allclose(op.last_reaction_gas_energy_W_m3,
                                           -op.last_reaction_solid_heat_W_m3,atol=1e-9)
                np.testing.assert_allclose(op.last_rate_mol_m3_s,out.rate_mol_m3_catalyst_s)

    def test_high_film_coefficient_approaches_no_film(self):
        base=build(film=True)
        op,c,_,ts,p=self.fields(base)
        out_nofilm=CoupledNonlinearPelletFVM(
            base,diffusivity_m2_s=1e-7,n_radial_cells=4).evaluate(c,ts,p)
        out_fast=CoupledNonlinearPelletFVM(
            base,diffusivity_m2_s=1e-7,n_radial_cells=4,
            mass_transfer_m_s=50.).evaluate(c,ts,p)
        np.testing.assert_allclose(out_fast.rate_mol_m3_catalyst_s,
                                   out_nofilm.rate_mol_m3_catalyst_s,rtol=2e-5)
        self.assertLess(out_fast.max_film_balance_residual_mol_m2_s,1e-7)

    def test_fvm_not_thiele_and_legacy_remains_selectable(self):
        model=build(pellet='spherical_first_order',film=False)
        op,c,_,ts,p=self.fields(model)
        self.assertIsNone(op.pellet_fvm)
        src,_=op.reaction_sources(c,ts,p)
        self.assertIsNotNone(op.last_pellet_result)
        self.assertIsNone(op.last_pellet_fvm_result)
        self.assertTrue(np.isfinite(src).all())

    def test_invalid_pellet_grid_rejected(self):
        model=build(nr_pellet=1)
        with self.assertRaises(ValueError):
            TwoTemperatureErgunEOSSpatialRHS(model)


if __name__=='__main__':unittest.main()
