"""Geometry and actual FV operator checks, no reacting reference assumption."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.numerics.grids.radial_grid import RadialGrid
from src.workflows.pseudohomogeneous_2d import read_config,build

def main():
    base=read_config(ROOT/'configs/bremer_radial_Nr16_100s.json')
    base['reactor']['Nz']=3
    rng=np.random.default_rng(71)
    for mode in ('uniform','wall','axis','both'):
        base['reactor'].update(radial_grid_mode=mode,radial_stretch_power=1.5)
        _,model,op=build(base)
        g=model.radial_grid;R=g.edges[-1]
        assert np.all(np.diff(g.edges)>0)
        np.testing.assert_allclose(g.area_weights.sum(),1,atol=1e-14)
        fa=rng.normal(size=(op.nz+1,op.nr));fr=rng.normal(size=(op.nz,op.nr+1))
        area=np.pi*np.diff(g.edges**2);volume=op.dz*area
        actual=np.sum(op._divergence(fa,fr)*volume)
        expected=np.sum((fa[0]-fa[-1])*area)-np.sum(fr[:,-1])*2*np.pi*R*op.dz
        np.testing.assert_allclose(actual,expected,atol=1e-14)
        # Exact -div(grad(r^2)) = -4, using physical face flux 2r.
        fr=np.broadcast_to(2*g.edges,(op.nz,op.nr+1))
        np.testing.assert_allclose(op._divergence(np.zeros_like(fa),fr),-4,atol=1e-12)
        print(mode, 'geometry + FV conservation + axis manufactured flux: PASS')
    for n in (4,16,64):
        for power in (1,1.5,2):
            old=RadialGrid.wall_stretched(n,.01,power)
            new=RadialGrid.graded(n,.01,'wall',power)
            np.testing.assert_array_equal(old.edges,new.edges)
            axis=RadialGrid.graded(n,.01,'axis',power)
            np.testing.assert_allclose(axis.edges,.01-old.edges[::-1],atol=1e-16)
    # Default config (without new key) retains historical wall stretching.
    base['reactor'].pop('radial_grid_mode')
    _,model,_=build(base)
    np.testing.assert_array_equal(model.radial_grid.edges,RadialGrid.wall_stretched(16,.01,1.5).edges)
    print('Legacy grid compatibility: PASS')
if __name__=='__main__':main()
