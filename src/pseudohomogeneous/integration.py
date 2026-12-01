"""Time integration and recovery of physical reactor states."""
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from src.models.reactor_2d.solvers.transient._state import pack_state


def integrate_1d(op, tm, times, c0, t0):
    start=perf_counter()
    sol=solve_ivp(op,(0,times[-1]),pack_state(c0,t0),method='BDF',
                  t_eval=times,rtol=tm['rtol'],atol=tm['atol'],
                  max_step=tm['max_step_s'] or np.inf,jac_sparsity=op.jac_sparsity())
    if not sol.success: raise RuntimeError(sol.message)
    state=sol.y.T.reshape(len(times),op.ns+1,op.nz,1)
    C=state[:,:op.ns,:,0]; T=state[:,op.ns,:,0]
    if C.min() < -10*tm['atol'] or T.min()<250:
        raise RuntimeError('Solution left physical/thermochemical range; tighten tolerances')
    return sol, C, T, start


def integrate_2d(op, tm, times, c0, t0):
    from datetime import datetime
    print('Started:',datetime.now().astimezone().isoformat(timespec='seconds'),flush=True)
    print(f'Starting 2D {op.nz} x {op.nr}, t_end={times[-1]:g} s',flush=True)
    from src.workflows.pressure_coordinates_2d import PressureCoordinates
    coordinates=PressureCoordinates(op)
    atol=np.full((op.ns+1,op.nz,op.nr),tm['atol'])
    atol[coordinates.pressure_index]=tm['pressure_atol_Pa']
    start=perf_counter()
    from scipy.integrate import BDF,Radau
    solver_base={'BDF':BDF,'Radau':Radau}[tm['method']]
    class ProgressSolver(solver_base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.report_wall=perf_counter()
            self.report_time=0.
        def step(self):
            message=super().step()
            now=perf_counter()
            if self.status != 'failed' and (now-self.report_wall>=30 or self.t-self.report_time>=10 or self.status=='finished'):
                print(f'Accepted t={self.t:.6g}/{times[-1]:g} s | elapsed={now-start:.1f} s | nfev={self.nfev}',flush=True)
                self.report_wall=now;self.report_time=self.t
            return message
    sol=solve_ivp(coordinates,(0,times[-1]),coordinates.encode(c0,t0),method=ProgressSolver,
                  t_eval=times,rtol=tm['rtol'],atol=atol.ravel(),
                  max_step=tm['max_step_s'] or np.inf,jac=coordinates.jacobian)
    if not sol.success: raise RuntimeError(sol.message)
    state=sol.y.T.reshape(len(times),op.ns+1,op.nz,op.nr)
    C=np.empty((len(times),op.ns,op.nz,op.nr)); T=state[:,op.ns].copy()
    for j in range(len(times)): C[j],_,_=coordinates.decode(sol.y[:,j])
    if not np.isfinite(state).all() or C.min() < -10*tm['atol'] or T.min()<250:
        raise RuntimeError('Solution left physical/thermochemical range; tighten tolerances')
    return sol, C, T, start
