"""independent limiting-identity and energy-conservation checks.

Verification is NOT experimental validation. The two splits describe different
interfacial transfer assumptions.
"""
from __future__ import annotations
import unittest
import numpy as np
from src.chemistry import RGAS
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot


def make_model(split="internal", *, reaction=True, film="none", t_end=0.01):
    cfg=FullChemistry2DConfig.from_flat(
        solver_type="transient_mol", algorithm_mode="normal", Nz=5, Nr=3,
        radial_discretization="fvm", flow_model="ergun_eos",
        energy_model="two_temperature", mass_transfer_model=film,
        gas_solid_mass_transfer_m_s=0.002,
        reaction_energy_split=split, reaction_enabled=reaction,
        initial_solid_temperature_K=550.,
        t_start_s=0., t_end_s=t_end, n_time_outputs=4,
        time_solver_method="BDF", time_solver_rtol=1e-6,
        time_solver_atol=1e-8, time_solver_max_step_s=0.005)
    return FullChemistry2DReactorModel.from_reactor_params(
        MethanationReactorParams(Ftot0=0.2,T_cool=500.,h_wall=350.),
        2.,0.025,config_2d=cfg)


class Patch81EnergySplitTests(unittest.TestCase):
    def test_invalid_split_rejected(self):
        with self.assertRaisesRegex(ValueError, "reaction_energy_split"):
            TwoTemperatureErgunEOSSpatialRHS(make_model("not_a_closure"))

    def test_internal_is_backward_compatible_default(self):
        model=make_model("internal")
        op=TwoTemperatureErgunEOSSpatialRHS(model)
        self.assertEqual(op.reaction_energy_split,"internal")
        c,tg,ts=op.initial_two_temperature_fields()
        dc,dg,ds=op.terms_two_temperature(c,tg,ts)
        src,_=op.reaction_sources(c,ts,op.last_flow_snapshot.axial_pressure_Pa)
        h,_=op.thermo(tg)
        u=h-RGAS*tg[None,:,:]
        np.testing.assert_allclose(op.last_reaction_gas_energy_W_m3,
                                   np.sum(u*src,axis=0),rtol=1e-12,atol=1e-6)

    def test_enthalpy_split_is_local_surface_chemical_enthalpy(self):
        op=TwoTemperatureErgunEOSSpatialRHS(make_model("enthalpy"))
        c,tg,ts=op.initial_two_temperature_fields()
        ts[:]=tg+3.
        op.terms_two_temperature(c,tg,ts)
        src,_=op.reaction_sources(c,ts,op.last_flow_snapshot.axial_pressure_Pa)
        h,_=op.thermo(ts)
        np.testing.assert_allclose(op.last_reaction_gas_energy_W_m3,
                                   np.sum(h*src,axis=0),rtol=1e-12,atol=1e-6)
        np.testing.assert_allclose(op.last_reaction_solid_heat_W_m3,
                                   -op.last_reaction_gas_energy_W_m3)

    def test_manufactured_steady_reaction_has_no_gas_heating_from_mole_contraction(self):
        # Manufacture exactly steady species transport: -div(N_i)+S_i=0.
        # Uniform Tg=Ts, no heat exchange or conduction. At constant T all
        # enthalpy convection is div(h_i*N_i), so gas dT/dt must vanish for
        # the enthalpy interface split. The legacy split does not obey this
        # *open-bed* limiting identity because it uses internal energy sources.
        results={}
        for split in ("internal","enthalpy"):
            op=TwoTemperatureErgunEOSSpatialRHS(make_model(split))
            c,tg,ts=op.initial_two_temperature_fields()
            src,_=op.reaction_sources(c,ts,op.flow.snapshot(c,tg).axial_pressure_Pa)
            flux=np.zeros((op.ns,op.nz+1,op.nr))
            flux[:,1:,:]=np.cumsum(src,axis=1)*op.dz
            zero_z=np.zeros_like(flux)
            zero_r=np.zeros((op.ns,op.nz,op.nr+1))
            op._transport_fluxes=lambda c,u: (flux,zero_z,zero_r)
            op.lax=op.lr=op.wall_h_eff=0.
            op.hgs_av=0.
            dc,dg,ds=op.terms_two_temperature(c,tg,ts)
            self.assertLess(np.max(np.abs(dc)),1e-12)
            results[split]=float(np.max(np.abs(dg)))
        self.assertLess(results["enthalpy"],1e-9)
        self.assertGreater(results["internal"],1.)

    def test_enthalpy_difference_has_expected_R_T_sum_S_identity(self):
        op=TwoTemperatureErgunEOSSpatialRHS(make_model("enthalpy"))
        c,tg,ts=op.initial_two_temperature_fields()
        h,_=op.thermo(tg)
        src,_=op.reaction_sources(c,ts,op.flow.snapshot(c,tg).axial_pressure_Pa)
        internal=np.sum((h-RGAS*tg[None,:,:])*src,axis=0)
        interface=np.sum(h*src,axis=0)
        np.testing.assert_allclose(interface-internal,RGAS*tg*np.sum(src,axis=0),rtol=1e-11,atol=1e-6)

    def test_both_splits_conserve_energy_and_species(self):
        for split in ("internal","enthalpy"):
            for film in ("none","film"):
                with self.subTest(split=split,film=film):
                    op=TwoTemperatureErgunEOSSpatialRHS(make_model(split,film=film))
                    c,tg,ts=op.initial_two_temperature_fields()
                    c=c.copy();c[0]*=np.linspace(1.,0.85,op.nz)[:,None]
                    tg=tg+np.linspace(0.,3.,op.nz)[:,None]
                    ts=ts+np.linspace(2.,6.,op.nr)[None,:]
                    budgets=audit_two_temperature_snapshot(op,c,tg,ts)
                    self.assertLess(np.max(np.abs(budgets.species_balance_rate_error_mol_s)),1e-10)
                    self.assertLess(abs(budgets.total_energy_balance_rate_error_W),1e-8)

    def test_two_temperature_enthalpy_solver_integrates(self):
        model=make_model("enthalpy",t_end=0.01)
        sol=model.solve()
        self.assertTrue(np.isfinite(sol.solid_temperature_K).all())
        self.assertTrue(np.isfinite(sol.temperature_K).all())
        self.assertEqual(sol.solid_temperature_K.shape,(4,5,3))

if __name__=="__main__": unittest.main()
