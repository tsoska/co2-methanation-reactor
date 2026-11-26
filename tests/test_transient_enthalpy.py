"""Stage-5 variable-cp, conservative total-internal-energy tests."""
import unittest

import numpy as np

from src.chemistry import RGAS
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._enthalpy_rhs import EnthalpyErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._flow import FlowSnapshot


def build_model(*, params=None, **kwargs):
    opts = dict(solver_type='transient_mol', algorithm_mode='normal',
                Nz=5, Nr=4, flow_model='ergun_eos', energy_model='enthalpy',
                reaction_enabled=False, t_end_s=.01, n_time_outputs=3)
    opts.update(kwargs)
    cfg = FullChemistry2DConfig.from_flat(**opts)
    params = params or MethanationReactorParams(Ftot0=.2, T_cool=550., h_wall=0.)
    return FullChemistry2DReactorModel.from_reactor_params(params, 2., .025, config_2d=cfg)


def block_flow(op):
    """Zero all molar advective face fluxes to make independent energy tests."""
    def snapshot(c, t):
        # Blocking advection must not disable the local-property update used
        # by the independently active diffusion and conduction operators.
        _, op.flow.k_ratio, op.flow.d_ratio = op.flow.transport.ratios(
            np.maximum(c,0), np.maximum(t,250.0))
        p = RGAS * np.maximum(c,0).sum(axis=0) * t
        return FlowSnapshot(np.mean(p,axis=1), p, np.zeros(op.nz+1), 0.0)
    op.flow.snapshot = snapshot


def cell_volume(op):
    return np.pi * op.radial_denominator[None,:] * op.dz


def internal_energy_rate(op, c, t, dc, dtemp):
    h, cp = op.thermo(t)
    u = h - RGAS * t[None,:,:]
    cv_bed = op.solid_rho_cp + op.eps*np.sum(c*(cp-RGAS),axis=0)
    return op.eps*np.sum(u*dc,axis=0) + cv_bed*dtemp


class TestEnthalpyMode(unittest.TestCase):
    def test_config_selection_and_legacy_retained(self):
        m = build_model()
        self.assertEqual(m.inputs.grid.transient_mol.energy_model, 'enthalpy')
        old = FullChemistry2DConfig.from_flat(solver_type='transient_mol', algorithm_mode='normal')
        self.assertEqual(old.transient_mol.energy_model,'legacy')
        with self.assertRaisesRegex(ValueError, 'requires flow_model=ergun_eos'):
            build_model(flow_model='frozen').solve()
        with self.assertRaisesRegex(ValueError, 'energy_model must be'):
            build_model(energy_model='typo').solve()

    def test_nasa_enthalpy_derivative_matches_heat_capacity(self):
        op = EnthalpyErgunEOSSpatialRHS(build_model(),reaction_enabled=False)
        for temperature in (350., 550., 850., 1250.):
            T = np.full((op.nz,op.nr),temperature)
            h,cp = op.thermo(T)
            hplus,_=op.thermo(T+1e-3)
            hminus,_=op.thermo(T-1e-3)
            np.testing.assert_allclose((hplus-hminus)/(2e-3),cp,rtol=2e-7,atol=1e-5)
            self.assertTrue(np.all(cp>RGAS))

    def test_open_inert_run_stays_finite_with_variable_cp(self):
        sol = build_model().solve()
        self.assertEqual(sol.numerical_method,'transient_mol_ergun_eos_enthalpy')
        self.assertEqual(sol.energy_model,'enthalpy')
        self.assertTrue(np.all(np.isfinite(sol.temperature_K)))
        self.assertLess(np.max(np.abs(sol.temperature_K-550.)), .01)

    def test_closed_adiabatic_reaction_conserves_internal_energy_instantaneously(self):
        m=build_model(reaction_enabled=True,
                      radial_species_diffusivity_m2_s=0.,axial_species_diffusivity_m2_s=0.,
                      radial_thermal_conductivity_W_m_K=0.,axial_thermal_conductivity_W_m_K=0.)
        op=EnthalpyErgunEOSSpatialRHS(m,reaction_enabled=True)
        block_flow(op)
        c=np.broadcast_to(op.frozen.inlet_concentrations_mol_m3[:,None,None],
                          (op.ns,op.nz,op.nr)).copy()
        T=np.full((op.nz,op.nr),550.)
        dc,dt=op.terms(c,T)
        self.assertGreater(np.mean(dt),0.)
        np.testing.assert_allclose(internal_energy_rate(op,c,T,dc,dt),0.,rtol=0.,atol=2e-7)
        stoich = m.stoichiometric_vector
        np.testing.assert_allclose(dc[0]/stoich[0],dc[2]/stoich[2],rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(op.last_energy_terms['wall_W_m3'],0.,atol=1e-12)

    def test_closed_adiabatic_diffusion_conserves_total_energy(self):
        m=build_model(reaction_enabled=False, axial_species_diffusivity_m2_s=0.,
                      axial_thermal_conductivity_W_m_K=0.,
                      radial_species_diffusivity_m2_s=3e-5,
                      radial_thermal_conductivity_W_m_K=.55)
        op=EnthalpyErgunEOSSpatialRHS(m,reaction_enabled=False)
        block_flow(op)
        c=np.broadcast_to(op.frozen.inlet_concentrations_mol_m3[:,None,None],
                          (op.ns,op.nz,op.nr)).copy()
        for k in range(op.nr):
            c[0,:,k] *= (1.+.07*np.cos(.7*k))
            c[1,:,k] *= (1.-.05*np.sin(.9*k))
        T=530 + (np.arange(op.nr)[None,:]*9.)+np.zeros((op.nz,1))
        dc,dt=op.terms(c,T)
        udot=internal_energy_rate(op,c,T,dc,dt)
        self.assertGreater(np.max(np.abs(udot)),0.)
        self.assertAlmostEqual(float(np.sum(udot*cell_volume(op))),0.,delta=1e-7)
        self.assertTrue(np.all(np.isfinite(dt)))

    def test_closed_wall_heat_loss_matches_energy_storage(self):
        m=build_model(params=MethanationReactorParams(Ftot0=.2,T_cool=500.,h_wall=350.),
                      reaction_enabled=False,
                      axial_species_diffusivity_m2_s=0.,radial_species_diffusivity_m2_s=0.,
                      axial_thermal_conductivity_W_m_K=0.,radial_thermal_conductivity_W_m_K=.55)
        op=EnthalpyErgunEOSSpatialRHS(m,reaction_enabled=False)
        block_flow(op)
        c=np.broadcast_to(op.frozen.inlet_concentrations_mol_m3[:,None,None],
                          (op.ns,op.nz,op.nr)).copy()
        T=np.full((op.nz,op.nr),550.)
        dc,dt=op.terms(c,T)
        self.assertLess(np.max(dt[:,-1]),0.)
        np.testing.assert_allclose(dt[:,:-1],0.,rtol=0,atol=1e-9)
        udot=internal_energy_rate(op,c,T,dc,dt)
        qwall=op.last_energy_terms['wall_W_m3']
        np.testing.assert_allclose(udot,qwall,rtol=1e-12,atol=1e-6)

    def test_reacting_run_heats_and_changes_composition(self):
        sol=build_model(reaction_enabled=True,t_end_s=.05,n_time_outputs=6).solve()
        self.assertGreater(np.max(sol.temperature_K[-1]),550.1)
        self.assertLess(np.mean(sol.concentration_mol_m3['CO2'][-1]),
                        np.mean(sol.concentration_mol_m3['CO2'][0]))
        self.assertTrue(np.all(sol.axial_pressure_Pa>0))

    def test_time_segment_restart_with_enthalpy(self):
        m=build_model(inlet_step_time_s=.005,
                      inlet_step_mole_fractions={'CO2':.1,'H2':.78,'N2':.12})
        sol=m.solve()
        self.assertEqual(sol.inlet_step_time_s,.005)
        self.assertTrue(np.isfinite(sol.temperature_K).all())


if __name__=='__main__':
    unittest.main()
