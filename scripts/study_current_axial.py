"""Run from project root: uv run python -m scripts.study_current_axial"""
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
from src.workflows.pseudohomogeneous_1d import build

OUT = Path("results/current_axial")
# name, mass dispersion, thermal model
CASES = [("both", True, "full"), ("heat", False, "full"),
         ("zero", False, "off"), ("mass_only", True, "off"),
         ("base", False, "static"), ("mass", True, "static")]


def run(name, mass, heat, nz):
    cfg = json.loads(Path("configs/reference_430K.json").read_text())
    cfg["reactor"]["Nz"] = nz
    _, _, op = build(cfg)
    if not mass:
        op._axial_dispersion_faces = lambda vel: 0.
    if heat == "off":
        zeros = np.zeros((nz, 1))
        op.axial_conductivities = lambda c, cp, vel: (zeros, zeros)
    elif heat == "static":
        full = op.axial_conductivities
        op.axial_conductivities = lambda c, cp, vel: (full(c, cp, vel)[0], 0.)
    c, t = op.initial_fields()
    tm = cfg["time"]
    times = np.linspace(0, 300, 81)
    sparsity = op.jac_sparsity()
    start = perf_counter()
    sol = solve_ivp(op, (0, 300), np.r_[c.ravel(), t.ravel()], method="BDF",
                    jac_sparsity=sparsity, t_eval=times, rtol=tm["rtol"],
                    atol=tm["atol"], max_step=tm["max_step_s"])
    elapsed = perf_counter() - start
    if not sol.success:
        raise RuntimeError(sol.message)
    fields = sol.y.T.reshape(-1, 6, nz, 1)
    temps = fields[:, 5, :, 0]
    x = []
    for state in fields:
        flow = op.flow.snapshot(state[:5], state[5])
        flux = op._convective_flux(state[:5], flow.face_velocity_m_s)
        x.append(1 - flux[0,-1,0] / flux[0,0,0])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT/f"{name}_{nz}.npz", time_s=times, z_m=op.z,
                        T_K=temps, conversion=x)
    peak = np.argmax(temps[-1])
    return dict(case=name, Nz=nz, seconds=elapsed, nfev=sol.nfev, njev=sol.njev,
                nlu=sol.nlu, Tmax_C=temps[-1,peak]-273.15, z_peak_m=op.z[peak],
                Tout_C=temps[-1,-1]-273.15, X_percent=100*x[-1],
                last_3p75s_change_K=np.max(abs(temps[-1]-temps[-2])))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"summary.csv").open("w", newline="") as stream:
        for i, (nz, case) in enumerate([(128, c) for c in CASES] +
                                       [(256, c) for c in CASES[:2]]):
            row = run(*case, nz)
            writer = csv.DictWriter(stream, fieldnames=row)
            if i == 0:
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)
