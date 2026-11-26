"""independently compare structured Jacobian to FD and solved state."""
import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from verification.legacy.run_transient_stage10b import build
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._pellet_fvm_coupled import CoupledNonlinearPelletFVM
from src.models.reactor_2d.solvers.transient._pellet_fvm_jacobian import assemble_pellet_jacobian


class TestStructuredPelletJacobian(unittest.TestCase):
    def setup_model(self, film=False):
        m = build(film=film)
        op=TwoTemperatureErgunEOSSpatialRHS(m)
        c,tg,ts=op.initial_two_temperature_fields()
        p=op.flow.snapshot(c,tg).axial_pressure_Pa
        runner=CoupledNonlinearPelletFVM(m,diffusivity_m2_s=1e-7,n_radial_cells=4,
                   mass_transfer_m_s=0.002 if film else None,fast_jacobian=True)
        return runner,c,ts,p

    def test_assembled_jacobian_matches_finite_difference(self):
        for film in (False,True):
            with self.subTest(film=film):
                runner,c,ts,p=self.setup_model(film)
                pellet=runner.pellet
                bulk=c[:,0,0]
                fn=runner._rate_function(ts[0,0],p[0])
                pellet._dependent_index=int(np.argmax(bulk))
                pellet._independent_indices=[i for i in range(len(bulk)) if i != pellet._dependent_index]
                if film:
                    slope=(pellet.radius/(3*runner.mass_transfer_m_s)*
                           (runner.nu-bulk/bulk.sum()*runner.nu.sum()))
                    extent=25.
                    surf=bulk+slope*extent
                else:
                    slope=None
                    surf=bulk
                solved=pellet.solve(surf,fn)
                core=solved.concentration_mol_m3.T[:,pellet._independent_indices].ravel()
                # Near a positive physical solution, not in a penalty region.
                core=0.97*core+0.03*np.tile(surf[pellet._independent_indices],pellet.nr)
                if film:
                    state=np.r_[core,extent]
                    def residual(y):
                        s=bulk+slope*y[-1]
                        b=pellet._balance(y[:-1],s,fn)
                        if isinstance(b,np.ndarray):return np.r_[b,1e4]
                        return np.r_[b[0],y[-1]-np.dot(b[2],pellet.volumes)/pellet.volumes.sum()]
                    jac=assemble_pellet_jacobian(pellet,core,surf,fn,film_slope=slope)
                else:
                    state=core
                    def residual(y):return pellet._balance(y,surf,fn)[0]
                    jac=assemble_pellet_jacobian(pellet,core,surf,fn)
                numeric=approx_derivative(residual,state,method='2-point')
                self.assertEqual(jac.shape,numeric.shape)
                self.assertLess(np.linalg.norm(jac-numeric)/np.linalg.norm(numeric),1e-5)

    def test_film_and_no_film_solutions_unchanged(self):
        for film in (False,True):
            with self.subTest(film=film):
                fast,c,ts,p=self.setup_model(film)
                options=dict(diffusivity_m2_s=1e-7,n_radial_cells=4,
                             mass_transfer_m_s=0.002 if film else None)
                ref=CoupledNonlinearPelletFVM(fast.kinetics.model,fast_jacobian=False,**options).evaluate(c,ts,p)
                actual=fast.evaluate(c,ts,p)
                np.testing.assert_allclose(actual.rate_mol_m3_catalyst_s,ref.rate_mol_m3_catalyst_s,
                                           atol=1e-9,rtol=1e-10)
                np.testing.assert_allclose(actual.effectiveness,ref.effectiveness,
                                           atol=1e-10,rtol=1e-10)
                np.testing.assert_allclose(actual.surface_concentrations_mol_m3,ref.surface_concentrations_mol_m3,
                                           atol=1e-8,rtol=1e-10)
                self.assertLess(actual.max_species_balance_residual_mol_m3_s,1e-7)
                self.assertLess(actual.max_film_balance_residual_mol_m2_s,1e-8)

    def test_no_reaction_analytical_limit_unchanged(self):
        from src.models.reactor_2d.solvers.transient._pellet_fvm import SphericalPelletFVM
        for use_jac in (False,True):
            pellet=SphericalPelletFVM(1e-3,1e-7,[-1.,1.,0.],8,use_local_jacobian=use_jac)
            out=pellet.solve([60.,20.,30.],lambda c: 0.)
            np.testing.assert_allclose(out.concentration_mol_m3,np.tile(np.array([60.,20.,30.])[:,None],(1,8)),atol=1e-7)

    def test_full_rhs_derivative_unchanged(self):
        from src.models.reactor_2d.solvers.transient._two_temperature_state import pack_two_temperature
        rhs_data=[]
        for enabled in (False,True):
            model=build(film=True,fast_jacobian=enabled)
            op=TwoTemperatureErgunEOSSpatialRHS(model)
            c,tg,ts=op.initial_two_temperature_fields()
            rhs_data.append(op(0.,pack_two_temperature(c,tg,ts)))
        np.testing.assert_allclose(rhs_data[0],rhs_data[1],atol=1e-9,rtol=1e-10)

if __name__=='__main__':unittest.main()
