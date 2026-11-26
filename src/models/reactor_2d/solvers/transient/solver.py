"""Physical-time method-of-lines solver (frozen-flow inlet-step verification)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from .....chemistry import RGAS
from ._rhs import TransientSpatialRHS
from ._ergun_rhs import ErgunEOSSpatialRHS
from ._enthalpy_rhs import EnthalpyErgunEOSSpatialRHS
from ._state import pack_state, unpack_state


@dataclass(frozen=True)
class Transient2DResult:
    t_s: np.ndarray
    z_m: np.ndarray
    r_m: np.ndarray
    temperature_K: np.ndarray                      # (Nt,Nz,Nr)
    concentration_mol_m3: dict[str, np.ndarray]     # each (Nt,Nz,Nr)
    pressure_Pa: float
    frozen_velocity_m_s: float
    max_eos_relative_mismatch_by_time: np.ndarray   # (Nt,)
    nfev: int
    numerical_method: str = "transient_mol_frozen_flow"
    inlet_step_time_s: float | None = None
    axial_pressure_Pa: np.ndarray | None = None  # (Nt,Nz), Ergun mode only
    axial_face_velocity_m_s: np.ndarray | None = None  # (Nt,Nz+1)
    max_radial_pressure_spread_relative_by_time: np.ndarray | None = None
    outlet_pressure_Pa: float | None = None
    energy_model: str = "legacy"
    solid_temperature_K: np.ndarray | None = None  # (Nt,Nz,Nr) two-temperature mode
    final_surface_concentration_mol_m3: dict[str, np.ndarray] | None = None  # film mode
    final_pellet_effectiveness_factor: np.ndarray | None = None  # (Nz,Nr)
    final_pellet_thiele_modulus: np.ndarray | None = None  # (Nz,Nr)
    final_pellet_fvm_mean_rate_mol_m3cat_s: np.ndarray | None = None
    final_pellet_fvm_solver_nfev: np.ndarray | None = None
    final_pellet_fvm_max_species_residual_mol_m3_s: float | None = None
    final_pellet_fvm_max_film_residual_mol_m2_s: float | None = None


def build_time_grid(config) -> np.ndarray:
    t0 = float(config.t_start_s)
    tf = float(config.t_end_s)
    n = int(config.n_time_outputs)
    if not (np.isfinite(t0) and np.isfinite(tf) and tf > t0):
        raise ValueError("Transient time interval must be finite and t_end_s > t_start_s")
    if n < 2 or n != config.n_time_outputs:
        raise ValueError("n_time_outputs must be integer >= 2")
    if config.time_solver_method not in ("BDF", "Radau"):
        raise ValueError("Physical-time solver supports BDF or Radau")
    for name in ("time_solver_rtol", "time_solver_atol"):
        val = float(getattr(config,name))
        if not (np.isfinite(val) and val > 0):
            raise ValueError(f"{name} must be positive and finite")
    step = config.time_solver_max_step_s
    if step is not None and not (np.isfinite(step) and step > 0):
        raise ValueError("time_solver_max_step_s must be positive or None")
    return np.linspace(t0, tf, n)


def _step_inlet_concentrations(model, op, cfg, t0: float, tf: float):
    """Validate optional composition-only step; return (time, C_after) or None.

    The full mole fraction vector must sum to one; this keeps P/(RT)
    unchanged at the boundary when T and P are fixed. No implicit re-normalization.
    """
    event_time = cfg.inlet_step_time_s
    fractions = cfg.inlet_step_mole_fractions
    if event_time is None and fractions is None:
        return None
    if event_time is None or fractions is None:
        raise ValueError("Both inlet_step_time_s and inlet_step_mole_fractions are required")
    event_time = float(event_time)
    if not (np.isfinite(event_time) and t0 < event_time < tf):
        raise ValueError("inlet_step_time_s must lie strictly inside the simulation time interval")
    if not isinstance(fractions, dict):
        raise ValueError("inlet_step_mole_fractions must be a species-to-fraction dictionary")
    unknown = set(fractions) - set(model.species_order)
    if unknown:
        raise ValueError(f"Unknown inlet species: {sorted(unknown)}")
    values = np.asarray([fractions.get(name, 0.0) for name in model.species_order], dtype=float)
    if (not np.all(np.isfinite(values)) or np.any(values < 0)
            or not np.isclose(np.sum(values), 1.0, atol=1.0e-10, rtol=0.0)):
        raise ValueError("Inlet mole fractions must be nonnegative, finite, and sum to 1")
    c_total = op.frozen.pressure_Pa / (RGAS * op.frozen.inlet_temperature_K)
    return event_time, values * c_total


def solve_transient_mol(model, *, initial_concentrations=None, initial_temperature=None, initial_solid_temperature=None) -> Transient2DResult:
    """Integrate all z/r cells in physical time, with optional composition step.

    Each segment has a smooth/constant RHS. A discontinuous inlet is handled
    by stopping at exactly t_step and restarting BDF with the continuous state.
    No update of pressure, velocity, heat capacity, or gas-density closure.
    """
    cfg = model.inputs.grid.transient_mol
    times = build_time_grid(cfg)
    if cfg.energy_model not in ("legacy", "enthalpy", "two_temperature"):
        raise ValueError("energy_model must be legacy, enthalpy or two_temperature")
    if cfg.mass_transfer_model not in ("none", "film"):
        raise ValueError('mass_transfer_model must be none or film')
    if cfg.mass_transfer_model == "film" and cfg.energy_model != "two_temperature":
        raise ValueError('mass_transfer_model=film requires energy_model=two_temperature')
    if cfg.pellet_model not in ('none', 'spherical_first_order', 'spherical_fvm'):
        raise ValueError('pellet_model must be none, spherical_first_order or spherical_fvm')
    if cfg.pellet_model != 'none' and cfg.energy_model != 'two_temperature':
        raise ValueError('pellet_model requires energy_model=two_temperature')
    if cfg.energy_model == "two_temperature":
        if cfg.flow_model != "ergun_eos":
            raise ValueError("two_temperature requires flow_model=ergun_eos")
        from ._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
        from ._two_temperature_solver import solve_two_temperature
        op_probe=TwoTemperatureErgunEOSSpatialRHS(model,reaction_enabled=cfg.reaction_enabled,
                                                 outlet_pressure_Pa=cfg.outlet_pressure_Pa)
        step=_step_inlet_concentrations(model,op_probe,cfg,float(times[0]),float(times[-1]))
        return solve_two_temperature(
            model,Transient2DResult,times,step,
            initial_concentrations=initial_concentrations,
            initial_temperature=initial_temperature,
            initial_solid_temperature=initial_solid_temperature,
        )
    if cfg.energy_model == "enthalpy" and cfg.flow_model != "ergun_eos":
        raise ValueError("energy_model=enthalpy requires flow_model=ergun_eos")
    if cfg.flow_model == "frozen":
        op = TransientSpatialRHS(model, reaction_enabled=cfg.reaction_enabled)
    elif cfg.flow_model == "ergun_eos":
        rhs_class = EnthalpyErgunEOSSpatialRHS if cfg.energy_model == "enthalpy" else ErgunEOSSpatialRHS
        op = rhs_class(model, reaction_enabled=cfg.reaction_enabled,
                       outlet_pressure_Pa=cfg.outlet_pressure_Pa)
    else:
        raise ValueError("flow_model must be 'frozen' or 'ergun_eos'")
    step = _step_inlet_concentrations(model, op, cfg, float(times[0]), float(times[-1]))
    c0, T0 = op.initial_fields()
    if initial_concentrations is not None:
        c0 = np.asarray(initial_concentrations, dtype=float)
    if initial_temperature is not None:
        T0 = np.asarray(initial_temperature, dtype=float)
    if c0.shape != (op.ns,op.nz,op.nr) or T0.shape != (op.nz,op.nr):
        raise ValueError("Initial fields have incompatible shapes")
    if not (np.all(np.isfinite(c0)) and np.all(np.isfinite(T0))):
        raise ValueError("Initial fields must be finite")
    if np.any(c0 < 0.0) or np.any(T0 <= 0.0):
        raise ValueError("Initial concentrations must be nonnegative and temperatures positive")

    solver_args = dict(
        method=cfg.time_solver_method, rtol=cfg.time_solver_rtol,
        atol=cfg.time_solver_atol,
        max_step=np.inf if cfg.time_solver_max_step_s is None else cfg.time_solver_max_step_s,
        jac_sparsity=op.jac_sparsity(), dense_output=True,
    )
    y = pack_state(c0,T0)
    sampled = np.empty((y.size,times.size), dtype=float)
    t0, tf = float(times[0]), float(times[-1])
    segments = [(t0,tf,op.frozen.inlet_concentrations_mol_m3)] if step is None else [
        (t0,step[0],op.frozen.inlet_concentrations_mol_m3),
        (step[0],tf,step[1]),
    ]
    nfev = 0
    for index,(a,b,cin) in enumerate(segments):
        op.set_inlet_concentrations(cin)
        solved = solve_ivp(op,(a,b),y,**solver_args)
        if not solved.success:
            raise RuntimeError(f"Physical-time BDF/Radau failed in segment {index+1}: {solved.message}")
        nfev += int(solved.nfev)
        # At a step, assign the exact step timestamp only once, using the
        # post-step segment (the state is continuous at the transition).
        mask = ((times >= a) if index == 0 else (times > a)) & (times <= b)
        if np.any(mask):
            sampled[:, mask] = solved.sol(times[mask])
        y = solved.y[:, -1]

    C = np.empty((times.size,op.ns,op.nz,op.nr))
    T = np.empty((times.size,op.nz,op.nr))
    for i in range(times.size):
        C[i],T[i] = unpack_state(sampled[:,i],op.ns,op.nz,op.nr)
    expected_c = op.frozen.pressure_Pa / (RGAS * T)
    if cfg.flow_model == "frozen":
        mismatch = np.max(np.abs(C.sum(axis=1)-expected_c)/expected_c,axis=(1,2))
        p_history=None
        face_u_history=None
        radial_p_spread=None
        outlet_p=None
    else:
        # p is explicitly reconstructed from EOS; mismatch is zero by
        # construction and is not an independent verification check.
        mismatch = np.zeros(len(times))
        p_history = np.empty((len(times),op.nz))
        face_u_history = np.empty((len(times),op.nz+1))
        radial_p_spread = np.empty(len(times))
        for k in range(len(times)):
            snap = op.flow.snapshot(C[k],T[k])
            p_history[k]=snap.axial_pressure_Pa
            face_u_history[k]=snap.face_velocity_m_s
            radial_p_spread[k]=snap.radial_pressure_spread_relative
        outlet_p=op.flow.pout
    return Transient2DResult(
        t_s=times,z_m=op.z,r_m=op.r,temperature_K=T,
        concentration_mol_m3={name:C[:,i].copy() for i,name in enumerate(model.species_order)},
        pressure_Pa=op.frozen.pressure_Pa,
        frozen_velocity_m_s=(op.frozen.velocity_m_s if cfg.flow_model == "frozen" else float("nan")),
        max_eos_relative_mismatch_by_time=mismatch,nfev=nfev,
        inlet_step_time_s=None if step is None else step[0],
        numerical_method=("transient_mol_frozen_flow" if cfg.flow_model == "frozen"
                          else "transient_mol_ergun_eos_enthalpy" if cfg.energy_model == "enthalpy"
                          else "transient_mol_ergun_eos"),
        energy_model=cfg.energy_model,
        axial_pressure_Pa=p_history,
        axial_face_velocity_m_s=face_u_history,
        max_radial_pressure_spread_relative_by_time=radial_p_spread,
        outlet_pressure_Pa=outlet_p,
    )


__all__ = ["Transient2DResult", "build_time_grid", "solve_transient_mol"]
