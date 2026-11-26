import json
from pathlib import Path
import numpy as np
from src.workflows.pseudohomogeneous_1d import run
cfg=json.loads(Path('configs/koschany_1d.json').read_text()); cfg['reactor']['Nz']=4
cfg['time'].update(t_end_s=.1,outputs=3,rtol=1e-8,atol=1e-10,max_step_s=.01)
a,_=run(cfg,plots=False,output_dir='/tmp/restart_a')
b,_=run(cfg,plots=False,restart='/tmp/restart_a/reactor_1d.npz',output_dir='/tmp/restart_b')
assert np.array_equal(b['T_K'][0],a['T_K'][-1])
assert np.array_equal(b['C_mol_m3'][0],a['C_mol_m3'][-1])
cfg['time']['t_end_s']=.2
c,_=run(cfg,plots=False,output_dir='/tmp/restart_c')
np.testing.assert_allclose(b['T_K'][-1],c['T_K'][-1],rtol=1e-7,atol=1e-5)
np.testing.assert_allclose(b['C_mol_m3'][-1],c['C_mol_m3'][-1],rtol=1e-6,atol=1e-5)
for nz,output in [(4,'/tmp/restart_a'),(5,'/tmp/restart_bad')]:
 cfg['reactor']['Nz']=nz
 try: run(cfg,plots=False,restart='/tmp/restart_a/reactor_1d.npz',output_dir=output)
 except ValueError: pass
 else: raise AssertionError('Invalid restart accepted')
print('PASS: transfer, split trajectory, source protection, mesh rejection')
