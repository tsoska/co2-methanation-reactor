"""donor-side enthalpy closure and pressure-storage verification.

This checks algebraic/thermodynamic consistency of the IMPLEMENTED closure;
not experimental validation of the physical surface temperature assumption.
"""
import unittest
import numpy as np
from src.chemistry import RGAS
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot
from tests.test_transient_energy_split81 import make_model


class DonorEnthalpyStage82Tests(unittest.TestCase):
    def _setup(self, *, film='none', reaction=True):
        op=TwoTemperatureErgunEOSSpatialRHS(make_model('donor_enthalpy',film=film,reaction=reaction),reaction_enabled=reaction)
        c,tg,ts=op.initial_two_temperature_fields()
        return op,c,tg,ts

    def test_donor_source_at_separate_temperatures(self):
        op,c,tg,ts=self._setup()
        tg=tg+2.0
        ts=ts+8.0
        op.terms_two_temperature(c,tg,ts)
        src,_=op.reaction_sources(c,ts,op.last_flow_snapshot.axial_pressure_Pa)
        hbulk,_=op.thermo(tg)
        hsurf,_=op.thermo(ts)
        donor=np.where(src>=0,hsurf,hbulk)
        np.testing.assert_allclose(op.last_reaction_gas_energy_W_m3,np.sum(donor*src,axis=0),rtol=1e-12,atol=1e-6)
        np.testing.assert_allclose(op.last_reaction_solid_heat_W_m3,-op.last_reaction_gas_energy_W_m3)

    def test_uniform_temperature_reduces_to_interface_enthalpy(self):
        op,c,tg,ts=self._setup()
        op.terms_two_temperature(c,tg,tg)
        src,_=op.reaction_sources(c,tg,op.last_flow_snapshot.axial_pressure_Pa)
        h,_=op.thermo(tg)
        np.testing.assert_allclose(op.last_reaction_gas_energy_W_m3,np.sum(h*src,axis=0),rtol=1e-12,atol=1e-6)

    def test_donor_reverse_reaction_direction_independent_of_species_identity(self):
        op,c,tg,ts=self._setup()
        tg=tg+2.0;ts=ts+6.0
        # Artificial reversible source sign pattern; we are testing only the
        # temperature-of-origin law, not the chemistry of a particular species.
        synthetic=np.zeros_like(c)
        synthetic[0]=2.3     # CO2 entering gas (reverse direction)
        synthetic[2]=-1.5    # CH4 leaving gas (reverse direction)
        op.reaction_sources=lambda cc,tt,pp: (synthetic.copy(),np.zeros_like(tt))
        op.terms_two_temperature(c,tg,ts)
        hg,_=op.thermo(tg);hs,_=op.thermo(ts)
        expected=np.sum(np.where(synthetic>=0,hs,hg)*synthetic,axis=0)
        np.testing.assert_allclose(op.last_reaction_gas_energy_W_m3,expected,rtol=1e-12,atol=1e-7)

    def test_enthalpy_pressure_identity_in_nonuniform_reacting_state(self):
        for film in ('none','film'):
            with self.subTest(film=film):
                op,c,tg,ts=self._setup(film=film)
                c=c.copy(); c[0]*=np.linspace(1.,0.9,op.nz)[:,None]
                tg=tg+np.linspace(0.,2.,op.nz)[:,None]
                ts=ts+np.linspace(0.,3.,op.nr)[None,:]
                dc,dtg,dts=op.terms_two_temperature(c,tg,ts)
                p_rate=RGAS*(np.sum(c,axis=0)*dtg+tg*np.sum(dc,axis=0))
                np.testing.assert_allclose(op.last_gas_pressure_rate_Pa_s,p_rate,rtol=1e-12,atol=1e-9)
                self.assertLess(np.max(np.abs(op.last_pressure_identity_residual_W_m3)),2e-6)
                b=audit_two_temperature_snapshot(op,c,tg,ts)
                self.assertLess(abs(b.total_energy_balance_rate_error_W),1e-8)
                self.assertLess(np.max(np.abs(b.species_balance_rate_error_mol_s)),1e-10)

    def test_zero_species_source_has_zero_interface_enthalpy_transfer(self):
        op,c,tg,ts=self._setup(reaction=False)
        ts=ts+10.0
        op.terms_two_temperature(c,tg,ts)
        np.testing.assert_allclose(op.last_reaction_gas_energy_W_m3,0.,atol=1e-12)

    def test_closed_zero_flow_reacting_temperature_finite(self):
        op,c,tg,ts=self._setup()
        op._transport_fluxes=lambda cc,vel:(np.zeros((op.ns,op.nz+1,op.nr)),np.zeros((op.ns,op.nz+1,op.nr)),np.zeros((op.ns,op.nz,op.nr+1)))
        op.lax=op.lr=op.wall_h_eff=0.
        dc,dtg,dts=op.terms_two_temperature(c,tg,ts)
        self.assertTrue(np.isfinite(dtg).all())
        self.assertTrue(np.isfinite(dts).all())
        self.assertLess(np.max(np.abs(op.last_pressure_identity_residual_W_m3)),1e-6)
        # At Tg=Ts the donor and surface enthalpy sources coincide: initial
        # Tg cooling is allowed, not used as a false failure criterion.
        self.assertLess(float(np.max(dtg)),0.)

if __name__=='__main__':unittest.main()
