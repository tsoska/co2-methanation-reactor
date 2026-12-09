"""Verification of the 2D closure, radial transport and conservative balances."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.workflows.pseudohomogeneous_2d import build,run,read_config
from src.workflows.pseudohomogeneous_1d import build as build_1d

ROOT=Path(__file__).resolve().parents[1]

class TestPseudo2D(unittest.TestCase):
    def config(self):
        return json.loads((ROOT/'configs/koschany_2d_smoke.json').read_text())

    def test_uniform_adiabatic_reduces_to_1d(self):
        cfg=self.config();cfg['cooling']['wall_heat_transfer_W_m2_K']=0
        _,m,op=build(cfg)
        one=copy.deepcopy(cfg);one['time'].pop('method',None);one['time'].pop('pressure_atol_Pa',None);one['reactor']['Nr']=1
        # Dimensional reduction requires the same constitutive laws, not
        # simply the same nominal geometry and inlet conditions.
        one['transport']={k:v for k,v in cfg['transport'].items() if k.startswith('axial_')}
        one['axial_dispersion_model']='edwards_richardson'
        one['axial_thermal_conductivity_model']='specchia' 
        one['model']='pseudohomogeneous_1d_integral_thiele'
        _,m1,o1=build_1d(one)
        c1,t1=o1.initial_fields()
        t1[:,0]+=np.linspace(0,30,o1.nz)
        c1[0,:,0]*=np.linspace(1,.8,o1.nz)
        c=np.repeat(c1,op.nr,axis=2);t=np.repeat(t1,op.nr,axis=1)
        dc,dt=op.terms(c,t);d1,dt1=o1.terms(c1,t1)
        np.testing.assert_allclose(dc,np.repeat(d1,op.nr,axis=2),rtol=1e-10,atol=1e-9)
        np.testing.assert_allclose(dt,np.repeat(dt1,op.nr,axis=1),rtol=1e-10,atol=1e-9)
        np.testing.assert_allclose(op.last_eta,np.repeat(o1.last_eta,op.nr,axis=1),rtol=1e-12)

    def test_radial_heat_flux_and_stretched_balance(self):
        cfg=self.config();cfg['reactor']['radial_stretch_power']=1.5
        _,m,op=build(cfg)
        c,t=op.initial_fields();op.reaction_enabled=False
        op.hwall=op.wall_h_eff=0
        t[:]=np.linspace(600,500,op.nr)
        _,dt=op.terms(c,t)
        self.assertTrue(np.isfinite(dt).all())
        # Conservative radial divergence integrates to zero for insulated boundaries.
        q=np.zeros((op.nz,op.nr+1));q[:,1:-1]=op.lr*(t[:,:-1]-t[:,1:])/op.radial_center_distances
        div=op._divergence(np.zeros((op.nz+1,op.nr)),q)
        self.assertTrue(np.all(div[:,0]<0));self.assertTrue(np.all(div[:,-1]>0))
        self.assertAlmostEqual(float(np.sum(div*op.radial_denominator)),0,places=10)
        with tempfile.TemporaryDirectory() as out:
            a,s=run(cfg,plots=False,output_dir=out)
            self.assertEqual(a['T_K'].shape[1:],(8,3))
            self.assertLess(s['max_mass_balance_residual_kg_s'],1e-12)
            self.assertLess(s['max_energy_balance_residual_W'],1e-7)
            self.assertGreater(np.ptp(a['T_K'][-1,-1]),0)
            self.assertTrue(np.all((a['eta']>=0)&(a['eta']<=1)))

    def test_axial_dispersion_uses_mole_fractions(self):
        _, _, op = build(self.config())
        c, t = op.initial_fields()
        t *= np.linspace(1., 1.5, op.nz)[:, None]
        c /= np.linspace(1., 1.5, op.nz)[None, :, None]
        def flux():
            op.last_flow_snapshot = op.flow.snapshot(c, t)
            return op._transport_fluxes(c, op.last_flow_snapshot.face_velocity_m_s)[1]
        np.testing.assert_allclose(flux(), 0., atol=1e-12)
        c[0, 0] *= 0.8
        j = flux()
        self.assertGreater(np.max(np.abs(j)), 1e-10)
        np.testing.assert_allclose(j.sum(axis=0), 0., atol=1e-12)

    def test_invalid_modes(self):
        for key,value in [('Nr',1),('Nr',2.5)]:
            cfg=self.config();cfg['reactor'][key]=value
            with self.assertRaises(ValueError):read_config(cfg)
        cfg=self.config();cfg['pellet']['film_mass_transfer']=True
        with self.assertRaises(ValueError):read_config(cfg)
        cfg=self.config();cfg['transport']['radial_thermal_conductivity_W_m_K']=0
        with self.assertRaises(ValueError):read_config(cfg)

if __name__=='__main__': unittest.main()
