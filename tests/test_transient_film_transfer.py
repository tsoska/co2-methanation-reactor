"""algebraic gas film, Stefan correction, and coupled 2-T verification."""
from __future__ import annotations
import unittest
import numpy as np
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot


def make_film_model(*, km=0.002, mode='film', react=True, end=0.008):
    cfg=FullChemistry2DConfig.from_flat(
        solver_type='transient_mol',algorithm_mode='normal',Nz=5,Nr=3,
        radial_discretization='fvm',flow_model='ergun_eos',
        energy_model='two_temperature',reaction_enabled=react,
        mass_transfer_model=mode,gas_solid_mass_transfer_m_s=km,
        t_start_s=0,t_end_s=end,n_time_outputs=4,
        time_solver_method='BDF',time_solver_rtol=2e-6,
        time_solver_atol=2e-8,time_solver_max_step_s=0.005)
    return FullChemistry2DReactorModel.from_reactor_params(
        MethanationReactorParams(Ftot0=0.2,T_cool=500.,h_wall=350.),
        2.0,0.025,config_2d=cfg)


class FilmTests(unittest.TestCase):
    def test_surface_conserves_total_concentration_and_stays_positive(self):
        model=make_film_model()
        op=TwoTemperatureErgunEOSSpatialRHS(model)
        c,tg,ts=op.initial_two_temperature_fields()
        p=op.flow.snapshot(c,tg).axial_pressure_Pa
        film=op.film.evaluate(c,ts,p)
        self.assertTrue(np.all(film.surface_concentrations_mol_m3>=0))
        np.testing.assert_allclose(film.surface_concentrations_mol_m3.sum(axis=0),
                                   c.sum(axis=0),rtol=2e-14,atol=1e-10)
        self.assertLess(float(np.max(film.surface_concentrations_mol_m3[0]-c[0])),0.)
        self.assertLess(float(np.max(film.surface_concentrations_mol_m3[1]-c[1])),0.)
        self.assertGreater(float(np.min(film.surface_concentrations_mol_m3[2]-c[2])),0.)

    def test_rate_satisfies_kinetic_film_balance(self):
        model=make_film_model(km=0.002)
        op=TwoTemperatureErgunEOSSpatialRHS(model)
        c,tg,ts=op.initial_two_temperature_fields()
        p=op.flow.snapshot(c,tg).axial_pressure_Pa
        film=op.film.evaluate(c,ts,p)
        for z in range(op.nz):
            for j in range(op.nr):
                r=op.film._rate(film.surface_concentrations_mol_m3[:,z,j],ts[z,j],p[z])
                self.assertAlmostEqual(r,film.rate_mol_m3_catalyst_s[z,j],delta=1e-7)
        nu=np.asarray(model.stoichiometric_vector)
        np.testing.assert_allclose(film.sources_mol_m3_bed_s,
                                   (1-op.eps)*nu[:,None,None]*film.rate_mol_m3_catalyst_s,
                                   atol=1e-11,rtol=1e-12)

    def test_rate_limited_by_film_and_recovers_at_large_k(self):
        model=make_film_model(km=0.002)
        op=TwoTemperatureErgunEOSSpatialRHS(model)
        c,tg,ts=op.initial_two_temperature_fields()
        p=op.flow.snapshot(c,tg).axial_pressure_Pa
        limited=op.film.evaluate(c,ts,p).rate_mol_m3_catalyst_s
        bulk=np.array([[op.film._rate(c[:,z,j],ts[z,j],p[z])
                        for j in range(op.nr)] for z in range(op.nz)])
        self.assertTrue(np.all(limited<bulk))
        fast=TwoTemperatureErgunEOSSpatialRHS(make_film_model(km=20.0))
        nearby=fast.film.evaluate(c,ts,p).rate_mol_m3_catalyst_s
        np.testing.assert_allclose(nearby,bulk,rtol=5e-3,atol=5e-5)

    def test_reversible_kinetics_allows_reverse_rate(self):
        model=make_film_model(km=0.01)
        op=TwoTemperatureErgunEOSSpatialRHS(model)
        c,tg,ts=op.initial_two_temperature_fields()
        # Product-rich gas with no fresh reactants: reverse methanation.
        c[:]=0.
        c[2]=220.
        c[3]=600.
        p=op.flow.snapshot(c,tg).axial_pressure_Pa
        result=op.film.evaluate(c,ts,p)
        self.assertLess(float(np.max(result.rate_mol_m3_catalyst_s)),0.)
        self.assertTrue(np.all(result.surface_concentrations_mol_m3>=0.))
        np.testing.assert_allclose(result.surface_concentrations_mol_m3.sum(axis=0),c.sum(axis=0),rtol=1e-13)

    def test_validations_and_disabled_mode(self):
        with self.assertRaises(ValueError):TwoTemperatureErgunEOSSpatialRHS(make_film_model(km=0.))
        with self.assertRaises(ValueError):TwoTemperatureErgunEOSSpatialRHS(make_film_model(km=-0.1))
        m=make_film_model(mode='none')
        self.assertIsNone(TwoTemperatureErgunEOSSpatialRHS(m).film)
        m=make_film_model(react=False)
        op=TwoTemperatureErgunEOSSpatialRHS(m,reaction_enabled=False)
        c,tg,ts=op.initial_two_temperature_fields()
        src,_=op.reaction_sources(c,ts,op.flow.snapshot(c,tg).axial_pressure_Pa)
        self.assertTrue(np.all(src==0.))

    def test_full_system_conserves_species_and_energy(self):
        model=make_film_model()
        op=TwoTemperatureErgunEOSSpatialRHS(model)
        c,tg,ts=op.initial_two_temperature_fields()
        c=c.copy();c[0]*=np.linspace(1.,0.8,op.nz)[:,None]
        tg=tg+np.linspace(0.,6.,op.nz)[:,None]
        ts=ts+np.linspace(0.,7.,op.nr)[None,:]
        audit=audit_two_temperature_snapshot(op,c,tg,ts)
        self.assertLess(float(np.max(np.abs(audit.species_balance_rate_error_mol_s))),1e-11)
        self.assertLess(abs(audit.total_energy_balance_rate_error_W),1e-8)

    def test_solve_and_export_surface_concentrations(self):
        model=make_film_model()
        result=model.solve()
        self.assertEqual(result.energy_model,'two_temperature')
        self.assertIsNotNone(result.final_surface_concentration_mol_m3)
        self.assertEqual(result.final_surface_concentration_mol_m3['CO2'].shape,(5,3))
        self.assertTrue(np.isfinite(result.solid_temperature_K).all())
        self.assertTrue(np.isfinite(result.axial_pressure_Pa).all())
        self.assertTrue(np.all(result.final_surface_concentration_mol_m3['CO2'] >=0.))


if __name__=='__main__':unittest.main()
