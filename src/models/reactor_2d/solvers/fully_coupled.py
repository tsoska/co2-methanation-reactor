"""
Fully coupled axial steady-state solver for the 2-D methanation reactor.

Solver identity
---------------
    solver_type = "fully_coupled"

Mathematical formulation
------------------------
All Nz+1 axial nodes are solved SIMULTANEOUSLY as a single large nonlinear
system.  The state vector contains the full 2-D field:

    x = [C(i,z,r), T(z,r), P(z), F(z)]    size = Ns*(Nz+1)*Nr + (Nz+1)*Nr + 2*(Nz+1)

Inlet boundary conditions (node z=0):
    C_i(r, 0)  = C_i^inlet
    T(r, 0)    = T_inlet
    P(0)       = P_inlet
    F_tot(0)   = F_inlet

Interior nodes z=1..Nz (backward-Euler advection + axial diffusion + radial):

Species:
    [u_z*C_i^z - u_{z-1}*C_i^{z-1}] / dz
        - D_ax * [C_i^{z+1} - 2*C_i^z + C_i^{z-1}] / dz^2
        - K_r^D C_i^z
        - nu_i * r^z * (1-eps)
        = 0                                                        (S)

    K_r^D = Nr x Nr radial diffusion matrix (zero-flux wall BC)
            K_r^D C_i  ~  (1/r) d/dr [r D_eff dC_i/dr]
            Pure matrix — no source vector (zero-flux BC).

Energy:
    [rho_cp^z u^z T^z - rho_cp^{z-1} u^{z-1} T^{z-1}] / dz
        - lam_ax * [T^{z+1} - 2*T^z + T^{z-1}] / dz^2
        - K_r^T^z T^z - b_r^T^z
        - (-dH) * r^z * (1-eps)
        = 0                                                        (E)

    K_r^T = Nr x Nr radial conduction matrix (Robin wall BC)
    b_r^T = Nr source vector from wall heat-flux (Robin BC term);
            not present in species equation because species wall BC is zero-flux.

Pressure:
    [P^z - P^{z-1}] / dz  =  -f_Ergun(u^z, props^z)              (P)

Total molar flow:
    [F^z - F^{z-1}] / dz  =  sum_i nu_i * <r^z>_A * A_cross       (F)

Note: the fully coupled solve includes the axial diffusion terms (D_ax, lam_ax) that
are absent from the method_of_lines and coupled_layer formulations.  This
makes it the most complete but computationally heaviest of the three solvers.

Residual scaling
----------------
All residuals are scaled to characteristic magnitude ~1 using reference
values derived from the inlet state:
    s_species     = u_0 * C_tot^0 / L     [mol/m2/s/m -> 1/m2]
    s_temperature = rho_cp_0 * u_0 * T_0 / L
    s_pressure    = P_0
    s_flow        = F_0

Initial guess
-------------
By default the solver warm-starts from a cheaper axial solver and then ramps
the axial diffusion terms with continuation.  That gives pseudo-transient
iteration a physically plausible hot-spot profile before it solves the fully
coupled residual.

Pseudocode
----------
    if use_mol_guess:
        x0 = pack( solve_method_of_lines(model) )
    else:
        x0 = pack( replicate_inlet_over_all_z )

    scales = compute_residual_scales(inlet_state)
    D_r   = build_radial_diffusion_operator()

    def R(x):
        C, T, P, F = unpack(x)
        enforce inlet BCs at z=0
        for z = 1..Nz:
            compute u(z), props(z) from area-averaged state
            compute rates(z), heat(z)
            assemble (S), (E), (P), (F) residuals / scales
        return residual_vector

    sol = scipy.optimize.root(R, x0, method=fully_coupled_method)
    if not converged and ||R||_inf <= accept_residual_inf:
        accept (near-converged)
    elif not converged:
        raise RuntimeError

Practical notes
---------------
- Convergence can be slow for large Nz (>64) without a good initial guess.
  Use fully_coupled_use_mol_initial_guess=True unless debugging.
- The krylov and df-sane methods are recommended for large systems.
  hybr is faster for small Nz but memory-intensive for large Nz.
- Residual history is stored in result.fully_coupled_residual_history for
  plotting and convergence analysis.
"""
from __future__ import annotations

import logging
import warnings
from types import SimpleNamespace
import numpy as np
from scipy.optimize import root

from ....chemistry import MixtureState, RGAS
from ....numerics.postprocessing import area_average
from ....physics.transport import PackedBedTransport
from ..equation.sources import total_flow_source_per_volume
from ..postprocess import build_full_chemistry_2d_result
from ._shared import (
    _build_diagnostics,
    _local_transport_state,
    _species_radial_diffusion_operator_matrix,
    _temperature_radial_conduction_operator,
    _unpack_state,
)
from .coupled_layer import solve_coupled_layer
from .method_of_lines import solve_method_of_lines

LOGGER = logging.getLogger(__name__)


class _FullyCoupledStagnation(RuntimeError):
    """Raised only after accepted nonlinear outer iterations stagnate."""


# ---------------------------------------------------------------------------
# State packing / unpacking for the global (3-D) state vector
# ---------------------------------------------------------------------------

def _global_shape(model) -> tuple[int, int, int]:
    return len(model.species_order), model.inputs.grid.Nz + 1, model.inputs.grid.Nr


def _pack_global_state(
    concentrations: np.ndarray,
    temperature: np.ndarray,
    pressure: np.ndarray,
    total_flow: np.ndarray,
) -> np.ndarray:
    """Pack the full 2-D field into a single 1-D vector for the root finder.

    Layout: [C (Ns*Nz_all*Nr), T (Nz_all*Nr), P (Nz_all), F (Nz_all)]
    """
    return np.concatenate(
        [
            np.asarray(concentrations, dtype=float).reshape(-1),
            np.asarray(temperature, dtype=float).reshape(-1),
            np.asarray(pressure, dtype=float).reshape(-1),
            np.asarray(total_flow, dtype=float).reshape(-1),
        ]
    )


def _global_unknown_scales(model, scales: dict[str, float]) -> np.ndarray:
    """Build the physical-state scaling vector for the nonlinear solve.

    The root finder operates on nondimensional variables y = x / x_scale.
    Physical states are reconstructed via x = y * x_scale.
    """
    species_count, axial_count, radial_count = _global_shape(model)

    concentration_scale = float(scales["concentration"])
    temperature_scale = float(scales["temperature"])
    pressure_scale = float(scales["pressure"])
    flow_scale = float(scales["flow"])

    return _pack_global_state(
        np.full((species_count, axial_count, radial_count), concentration_scale, dtype=float),
        np.full((axial_count, radial_count), temperature_scale, dtype=float),
        np.full(axial_count, pressure_scale, dtype=float),
        np.full(axial_count, flow_scale, dtype=float),
    )


def _unpack_global_state(model, state: np.ndarray, *, smooth_floors: bool):
    """Unpack the global state vector into (C, T, P, F) arrays.

    The `smooth_floors` argument is retained for call-site readability; the
    actual C-inf/normal behavior is selected by model.inputs.grid.algorithm_mode.
    """
    species_count, axial_count, radial_count = _global_shape(model)
    cursor = 0

    c_size = species_count * axial_count * radial_count
    concentrations = np.asarray(state[cursor:cursor + c_size], dtype=float).reshape(
        species_count, axial_count, radial_count
    )
    cursor += c_size

    t_size = axial_count * radial_count
    temperature = np.asarray(state[cursor:cursor + t_size], dtype=float).reshape(
        axial_count, radial_count
    )
    cursor += t_size

    pressure = np.asarray(state[cursor:cursor + axial_count], dtype=float)
    cursor += axial_count
    total_flow = np.asarray(state[cursor:cursor + axial_count], dtype=float)

    concentrations = model.floor_concentration(concentrations)
    temperature = model.floor_value(temperature, model.inputs.grid.temperature_floor_K, beta=0.1)
    pressure = model.floor_value(pressure, model.inputs.grid.pressure_floor_Pa, beta=1e-4)
    total_flow = model.floor_value(total_flow, model.inputs.grid.total_flow_floor_mol_per_s, beta=1e12)
    return concentrations, temperature, pressure, total_flow


# ---------------------------------------------------------------------------
# Helpers: inlet state, initial guess
# ---------------------------------------------------------------------------

def _inlet_state(model) -> tuple[np.ndarray, np.ndarray, float, float]:
    return model.initial_profiles()


def _pack_2d_result(model, result) -> np.ndarray:
    """Pack a completed 2-D solver result into the global state vector format."""
    concentrations = np.stack(
        [np.asarray(result.concentration_mol_m3[name], dtype=float)
         for name in model.species_order],
        axis=0,
    )
    return _pack_global_state(
        concentrations,
        np.asarray(result.temperature_K, dtype=float),
        np.asarray(result.pressure_bar, dtype=float) * 1.0e5,
        np.asarray(result.total_molar_flow_mol_s, dtype=float),
    )


def _build_initial_guess(model, result_type) -> np.ndarray:
    """Build the initial guess for the global Newton iteration.

    Options:
      fully_coupled_initial_guess_solver = "method_of_lines"
      fully_coupled_initial_guess_solver = "coupled_layer"
      fully_coupled_initial_guess_solver = "inlet"

    If ``fully_coupled_initial_guess_solver`` is omitted, the legacy boolean
    warm-start switch chooses either the method-of-lines profile or a replicated
    inlet state.
    """
    grid = model.inputs.grid

    configured_guess_solver = getattr(grid, "fully_coupled_initial_guess_solver", None)
    if configured_guess_solver is None:
        use_warm_start = bool(getattr(grid, "fully_coupled_use_mol_initial_guess", True))
        guess_solver = "method_of_lines" if use_warm_start else "inlet"
    else:
        guess_solver = str(configured_guess_solver).strip().lower()

    if guess_solver in {"method_of_lines", "mol"}:
        with warnings.catch_warnings(record=True) as captured_warnings:
            warnings.simplefilter("always", RuntimeWarning)
            result = solve_method_of_lines(model, result_type)
        benign_bdf_warning_count = 0
        for warning_record in captured_warnings:
            warning_message = str(warning_record.message)
            warning_filename = str(getattr(warning_record, "filename", ""))
            if (
                warning_record.category is RuntimeWarning
                and "invalid value encountered in subtract" in warning_message
                and "scipy" in warning_filename
                and "_ivp" in warning_filename
                and "bdf" in warning_filename
            ):
                benign_bdf_warning_count += 1
                continue
            warnings.warn_explicit(
                warning_record.message,
                warning_record.category,
                warning_record.filename,
                warning_record.lineno,
            )
        if benign_bdf_warning_count > 0:
            LOGGER.info(
                "[fully_coupled] MOL warm-start emitted %d SciPy BDF RuntimeWarning(s) "
                "('invalid value encountered in subtract'); continuing with computed warm start.",
                benign_bdf_warning_count,
            )
        return _pack_2d_result(model, result)

    if guess_solver in {"coupled_layer", "layer", "implicit_layer"}:
        return _pack_2d_result(model, solve_coupled_layer(model, result_type))

    if guess_solver not in {"inlet", "replicated_inlet", "flat"}:
        raise ValueError(
            f"Unknown fully_coupled_initial_guess_solver={guess_solver!r}. "
            "Use 'method_of_lines', 'coupled_layer', or 'inlet'."
        )

    concentrations, temperature, pressure, total_flow = _inlet_state(model)
    _Ns, axial_count, _Nr = _global_shape(model)
    return _pack_global_state(
        np.repeat(concentrations[:, None, :], axial_count, axis=1),
        np.repeat(temperature[None, :], axial_count, axis=0),
        np.full(axial_count, pressure, dtype=float),
        np.full(axial_count, total_flow, dtype=float),
    )


# ---------------------------------------------------------------------------
# Local transport at a single z-node for the global residual
# ---------------------------------------------------------------------------

def _node_mole_fractions(model, c_at_z: np.ndarray) -> dict[str, float]:
    weights = model.weights
    means = [float(area_average(c_at_z[i], weights)) for i in range(len(model.species_order))]
    total = float(model.floor_concentration(sum(means)))
    return {name: float(model.safe_divide(means[i], total)) for i, name in enumerate(model.species_order)}


def _node_transport(model, c_at_z, T_at_z, P, F):
    """Compute velocity and mixture properties at a single axial node."""
    geometry = model.inputs.geometry
    T_mean = float(model.floor_value(area_average(T_at_z, model.weights), model.inputs.grid.temperature_floor_K, beta=0.1))
    P_safe = float(model.floor_value(P, model.inputs.grid.pressure_floor_Pa, beta=1e-4))
    F_safe = float(model.floor_value(F, model.inputs.grid.total_flow_floor_mol_per_s, beta=1e12))
    C_tot = float(model.floor_concentration(P_safe / (RGAS * T_mean)))
    u = float(model.floor_value(F_safe / (C_tot * geometry.cross_section_area_m2), 1e-12))
    safe_c = model.floor_concentration(c_at_z)
    state = MixtureState(
        pressure_Pa=P_safe, temperature_K=T_mean,
        mole_fractions=_node_mole_fractions(model, safe_c),
    )
    props = model.catalog.mixture_properties(state)
    return u, props


# ---------------------------------------------------------------------------
# Residual scaling derived from inlet state
# ---------------------------------------------------------------------------

def _compute_residual_scales(
    model,
    inlet_c: np.ndarray,
    inlet_T: np.ndarray,
    inlet_P: float,
    inlet_F: float,
) -> dict[str, float]:
    """Compute normalisation constants for the fully coupled residual.

    All quantities are derived from the inlet slice so that scaled residuals
    have characteristic magnitude ~1 at the inlet face.
    """
    geometry = model.inputs.geometry
    grid = model.inputs.grid
    dz = float(model.floor_value(geometry.length_m / grid.Nz, 1e-30))
    C_tot = float(model.floor_value(area_average(np.sum(inlet_c, axis=0), model.weights), 1e-30))
    u0 = float(model.floor_value(inlet_F / (C_tot * geometry.cross_section_area_m2), 1e-12, beta=1e12))
    T0 = float(model.floor_value(area_average(inlet_T, model.weights), model.inputs.grid.temperature_floor_K, beta=0.1))
    state = MixtureState(
        pressure_Pa=inlet_P, temperature_K=T0,
        mole_fractions=model.inputs.inlet.normalized_mole_fractions(),
    )
    props = model.catalog.mixture_properties(state)
    rho_cp = float(model.floor_value(props.density_kg_per_m3 * props.cp_mass_J_per_kg_K, 1e-12, beta=1e12))
    P0 = float(model.floor_value(inlet_P, model.inputs.grid.pressure_floor_Pa, beta=1e-4))
    F0 = float(model.floor_value(inlet_F, model.inputs.grid.total_flow_floor_mol_per_s, beta=1e12))
    return {
        "concentration": float(model.floor_value(C_tot, 1e-30)),
        "temperature": float(model.floor_value(np.max(inlet_T), model.inputs.grid.temperature_floor_K, beta=0.1)),
        "pressure": P0,
        "flow": F0,
        "species_residual": float(model.floor_value(u0 * C_tot / dz, 1e-30)),
        "temperature_residual": float(model.floor_value(rho_cp * u0 * T0 / dz, 1e-30)),
        "pressure_residual": float(model.floor_value(P0 / dz, 1e-30)),
        "flow_residual": float(model.floor_value(F0 / dz, 1e-30)),
    }


# ---------------------------------------------------------------------------
# Axial FVM stencils (used inside the global residual)
# ---------------------------------------------------------------------------

def _axial_laplacian(values: np.ndarray, z_index: int, dz: float) -> np.ndarray:
    """Second-order centred Laplacian; one-sided at the last node."""
    if z_index == values.shape[0] - 1:
        return (values[z_index - 1] - values[z_index]) / dz ** 2
    return (values[z_index + 1] - 2.0 * values[z_index] + values[z_index - 1]) / dz ** 2


def _axial_backward_flux_divergence(
    flux_values: np.ndarray, z_index: int, dz: float
) -> np.ndarray:
    """First-order backward-difference flux divergence (upwind)."""
    return (flux_values[z_index] - flux_values[z_index - 1]) / dz


# ---------------------------------------------------------------------------
# Fully coupled residual implementation
# ---------------------------------------------------------------------------

def _fully_coupled_residual(
    model,
    state: np.ndarray,
    scales: dict[str, float],
    D_r: np.ndarray,
    porosity_factor: float,
    axial_diffusion_scale: float = 1.0,
    source_scale: float = 1.0,
) -> np.ndarray:
    """Evaluate the full coupled residual vector R(x).

    Equation layout per z-node (node 0 = inlet BCs, nodes 1..Nz = interior):
        - node 0: C = C_inlet, T = T_inlet, P = P_inlet, F = F_inlet
        - node z: (S), (E), (P), (F) as described in module docstring
    """
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    axial_diffusion_multiplier = 1.0 if bool(getattr(grid, "fully_coupled_include_axial_diffusion", True)) else 0.0
    _Ns, axial_count, _Nr = _global_shape(model)
    dz = geometry.length_m / grid.Nz
    source_multiplier = float(source_scale)

    concentrations, temperature, pressure, total_flow = _unpack_global_state(
        model, state, smooth_floors=False
    )
    c_in, T_in, P_in, F_in = _inlet_state(model)

    R_c = np.zeros_like(concentrations)
    R_T = np.zeros_like(temperature)
    R_P = np.zeros_like(pressure)
    R_F = np.zeros_like(total_flow)

    # --- inlet boundary conditions ---
    R_c[:, 0, :] = (concentrations[:, 0, :] - c_in) / scales["concentration"]
    R_T[0, :] = (temperature[0, :] - T_in) / scales["temperature"]
    R_P[0] = (pressure[0] - P_in) / scales["pressure"]
    R_F[0] = (total_flow[0] - F_in) / scales["flow"]

    # --- pre-compute per-node quantities ---
    velocities = np.zeros(axial_count)
    rho_cps = np.zeros(axial_count)
    lam_axials = np.zeros(axial_count)
    rates_z = np.zeros((axial_count, grid.Nr))
    heat_z = np.zeros((axial_count, grid.Nr))
    radial_T_terms = np.zeros((axial_count, grid.Nr))
    dPdz_z = np.zeros(axial_count)
    flow_sources_z = np.zeros(axial_count)

    for zi in range(axial_count):
        u, props = _node_transport(
            model, concentrations[:, zi, :], temperature[zi], pressure[zi], total_flow[zi]
        )
        L_r_T = _temperature_radial_conduction_operator(model, props, u)
        
        safe_c = model.floor_concentration(concentrations[:, zi, :])
        safe_T = model.floor_value(temperature[zi], model.inputs.grid.temperature_floor_K, beta=0.1)
        safe_P = float(model.floor_value(pressure[zi], model.inputs.grid.pressure_floor_Pa, beta=1e-4))
        
        rates, _, heat_release = model.cell_reaction_terms(
            safe_c, safe_T, safe_P
        )
        velocities[zi] = u
        rho_cps[zi] = float(
            model.floor_value(
                props.density_kg_per_m3 * props.cp_mass_J_per_kg_K,
                1e-12,
                beta=1e12,
            )
        )
        lam_axials[zi] = float(
            model.smooth_max(
                grid.axial_thermal_conductivity_W_m_K,
                PackedBedTransport.effective_radial_thermal_conductivity(
                    geometry, model.inputs.catalyst, props, u
                ),
                beta=20.0,
            )
        )
        rates_z[zi] = source_multiplier * rates
        heat_z[zi] = source_multiplier * heat_release
        radial_T_terms[zi] = L_r_T.matrix @ temperature[zi] + L_r_T.source
        dPdz_z[zi] = PackedBedTransport.ergun_dPdz(geometry, props, u)
        flow_sources_z[zi] = source_multiplier * (
            total_flow_source_per_volume(
                model.stoichiometric_vector, rates, model.weights, geometry.bed_porosity
            )
            * geometry.cross_section_area_m2
        )

    # --- advective flux arrays ---
    species_fluxes = velocities[None, :, None] * concentrations       # (Ns, Nz+1, Nr)
    heat_fluxes = rho_cps[:, None] * velocities[:, None] * temperature  # (Nz+1, Nr)

    # --- interior node residuals ---
    for zi in range(1, axial_count):
        for si, nu in enumerate(model.stoichiometric_vector):
            # (S): backward advection - axial diffusion - radial diffusion - source = 0
            R_c[si, zi] = (
                _axial_backward_flux_divergence(species_fluxes[si], zi, dz)
                - axial_diffusion_multiplier * float(axial_diffusion_scale) * grid.axial_species_diffusivity_m2_s * _axial_laplacian(
                    concentrations[si], zi, dz
                )
                - D_r @ concentrations[si, zi]
                - nu * rates_z[zi] * porosity_factor
            ) / scales["species_residual"]

        # (E): backward advection - axial diffusion - radial - heat = 0
        R_T[zi] = (
            _axial_backward_flux_divergence(heat_fluxes, zi, dz)
            - axial_diffusion_multiplier * float(axial_diffusion_scale) * lam_axials[zi] * _axial_laplacian(temperature, zi, dz)
            - radial_T_terms[zi]
            - heat_z[zi]
        ) / scales["temperature_residual"]

        # (P): backward difference = Ergun
        R_P[zi] = (
            (pressure[zi] - pressure[zi - 1]) / dz - dPdz_z[zi]
        ) / scales["pressure_residual"]

        # (F): backward difference = source
        R_F[zi] = (
            (total_flow[zi] - total_flow[zi - 1]) / dz - flow_sources_z[zi]
        ) / scales["flow_residual"]

    residual = _pack_global_state(R_c, R_T, R_P, R_F)
    if not np.all(np.isfinite(residual)):
        raise FloatingPointError("[fully_coupled] residual produced non-finite values")
    return residual


def _global_residual_block_report(model, residual: np.ndarray) -> str:
    species_count, axial_count, radial_count = _global_shape(model)

    cursor = 0
    c_size = species_count * axial_count * radial_count
    R_c = residual[cursor:cursor + c_size].reshape(species_count, axial_count, radial_count)
    cursor += c_size

    t_size = axial_count * radial_count
    R_T = residual[cursor:cursor + t_size].reshape(axial_count, radial_count)
    cursor += t_size

    R_P = residual[cursor:cursor + axial_count]
    cursor += axial_count
    R_F = residual[cursor:cursor + axial_count]

    def max_entry(arr: np.ndarray):
        abs_arr = np.abs(arr)
        flat_index = int(np.argmax(abs_arr))
        index = np.unravel_index(flat_index, arr.shape)
        return float(abs_arr[index]), index

    c_max, c_idx = max_entry(R_c)
    t_max, t_idx = max_entry(R_T)
    p_max, p_idx = max_entry(R_P)
    f_max, f_idx = max_entry(R_F)

    species_name = model.species_order[c_idx[0]]

    return (
        "fully-coupled residual block maxima:\n"
        f"  species     max={c_max:.3e} at species={species_name}, z_index={c_idx[1]}, r_index={c_idx[2]}\n"
        f"  temperature max={t_max:.3e} at z_index={t_idx[0]}, r_index={t_idx[1]}\n"
        f"  pressure    max={p_max:.3e} at z_index={p_idx[0]}\n"
        f"  flow        max={f_max:.3e} at z_index={f_idx[0]}"
    )


def _compute_physics_diagnostics(
    model, state: np.ndarray
) -> dict[str, float]:
    concentrations, temperature, pressure, total_flow = _unpack_global_state(
        model, state, smooth_floors=False
    )
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    dz = geometry.length_m / grid.Nz
    axial_count = grid.Nz + 1
    
    T_max = float(np.max(temperature))
    T_mean = float(np.mean([float(area_average(temperature[zi], model.weights)) for zi in range(axial_count)]))
    
    def get_bulk_x_co2(zi):
        c_slice = concentrations[:, zi, :]
        mean_c = [float(area_average(c_slice[i], model.weights)) for i in range(len(model.species_order))]
        c_tot = sum(mean_c)
        return mean_c[model.species_order.index("CO2")] / max(c_tot, 1e-30)
        
    inlet_co2_flow = total_flow[0] * get_bulk_x_co2(0)
    outlet_co2_flow = total_flow[-1] * get_bulk_x_co2(-1)
    conversion = 1.0 - (outlet_co2_flow / max(inlet_co2_flow, 1e-30)) if inlet_co2_flow > 1e-12 else 0.0
    
    def get_mass_flow(zi):
        u, _ = _node_transport(model, concentrations[:, zi, :], temperature[zi], pressure[zi], total_flow[zi])
        mass = 0.0
        for i, name in enumerate(model.species_order):
            mw = model.catalog.species[name].molecular_weight_kg_per_mol
            mass += mw * float(area_average(concentrations[i, zi, :], model.weights))
        return u * geometry.cross_section_area_m2 * mass
        
    mass_in = get_mass_flow(0)
    mass_out = get_mass_flow(-1)
    mass_error = (mass_out - mass_in) / max(mass_in, 1e-30)
    
    def get_enthalpy_flow(zi):
        u, _ = _node_transport(model, concentrations[:, zi, :], temperature[zi], pressure[zi], total_flow[zi])
        H = 0.0
        for i, name in enumerate(model.species_order):
            T_array = temperature[zi]
            h_i = RGAS * T_array * model.catalog.species[name].nasa.h_RT(T_array)
            flux_i = concentrations[i, zi, :] * h_i
            H += float(area_average(flux_i, model.weights))
        return u * geometry.cross_section_area_m2 * H
        
    H_in = get_enthalpy_flow(0)
    H_out = get_enthalpy_flow(-1)
    
    Q_in = 0.0
    for zi in range(1, axial_count):
        u, props = _node_transport(model, concentrations[:, zi, :], temperature[zi], pressure[zi], total_flow[zi])
        wall_h = PackedBedTransport.wall_to_bed_heat_transfer(
            geometry, model.inputs.catalyst, props, u, area_factor=model.inputs.heat_transfer.area_factor
        )
        effective_wall_h = 0.5 * (wall_h + model.inputs.heat_transfer.wall_heat_transfer_W_per_m2_K)
        Q_in += effective_wall_h * (model.inputs.heat_transfer.wall_temperature_K - temperature[zi][-1]) * np.pi * geometry.diameter_m * dz
        
    energy_error = (H_out - H_in - Q_in) / max(abs(H_in), 1e-30)
    
    return {
        "T_max": T_max,
        "T_mean": T_mean,
        "X_CO2": conversion,
        "mass_err": mass_error,
        "energy_err": energy_error
    }


# ---------------------------------------------------------------------------
# Public solver entry point
# ---------------------------------------------------------------------------

def solve_fully_coupled(model, result_type):
    """Solve the 2-D reactor as a single large simultaneous nonlinear system.

    Assembles the full (Ns*(Nz+1)*Nr + ...) residual and uses
    scipy.optimize.root to find the fully coupled solution.  See module docstring
    for the full mathematical formulation.

    Parameters
    ----------
    model : FullChemistry2DReactorModel
    result_type : type

    Returns
    -------
    result : result_type instance with numerical_diagnostics,
             fully_coupled_residual_history, fully_coupled_residual_evaluations
             attributes attached.
    """
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    z = np.linspace(0.0, geometry.length_m, grid.Nz + 1)

    c_in, T_in, P_in, F_in = _inlet_state(model)
    method_name = str(grid.fully_coupled_method)
    method = method_name.lower()
    if bool(getattr(grid, "fully_coupled_print_residual_log", True)):
        LOGGER.info("[fully_coupled] selected nonlinear method: fully_coupled:%s", method_name)
    scales = _compute_residual_scales(model, c_in, T_in, P_in, F_in)
    x0 = _build_initial_guess(model, result_type)
    x_scale = _global_unknown_scales(model, scales)
    x_scale = np.maximum(x_scale, 1.0e-300)
    y0 = x0 / x_scale
    D_r = _species_radial_diffusion_operator_matrix(model)
    porosity_factor = 1.0 - geometry.bed_porosity

    # --- residual tracking ---
    residual_history: list[dict[str, float | int]] = []
    eval_counter = 0
    log_every = max(int(getattr(grid, "fully_coupled_residual_log_every_nfev", 5)), 1)
    print_log = bool(getattr(grid, "fully_coupled_print_residual_log", True))
    state_size = int(x0.size)
    dense_like_methods = {"hybr", "broyden1"}
    if method_name.lower() in dense_like_methods and state_size > 800:
        raise RuntimeError(
            f"[fully_coupled:{method_name}] skipped before solve: state_size={state_size} is too large for "
            "dense or inverse-Jacobian nonlinear solve setup. Use krylov for large fully coupled systems, "
            "or reduce Nz/Nr below the dense-solver threshold."
        )
    stagnation_enabled = bool(getattr(grid, "fully_coupled_stagnation_enabled", True))
    stagnation_min_evals = max(int(getattr(grid, "fully_coupled_stagnation_min_evaluations", 30)), 1)
    stagnation_patience = max(int(getattr(grid, "fully_coupled_stagnation_patience_evaluations", 40)), 1)
    stagnation_rel_improvement = float(getattr(grid, "fully_coupled_stagnation_relative_improvement", 1.0e-4))

    def _record(
        state: np.ndarray,
        residual: np.ndarray,
        continuation_stage: int,
        axial_scale: float,
        source_scale: float,
    ) -> None:
        nonlocal eval_counter
        eval_counter += 1
        r_inf = float(np.linalg.norm(residual, ord=np.inf))
        if method_name.lower() == "pseudo_transient":
            return
        if eval_counter != 1 and eval_counter % log_every != 0:
            return
        r_l2 = float(np.linalg.norm(residual))
        x_l2 = float(np.linalg.norm(state))
        diag = _compute_physics_diagnostics(model, state)
        residual_history.append(
            {
                "kind": "residual_evaluation",
                "continuation_stage": continuation_stage,
                "axial_diffusion_scale": float(axial_scale),
                "source_scale": float(source_scale),
                "residual_evaluation": eval_counter,
                "residual_norm_inf": r_inf,
                "residual_norm_l2": r_l2,
                "state_norm_l2": x_l2,
                "T_max": diag["T_max"],
                "T_mean": diag["T_mean"],
                "X_CO2": diag["X_CO2"],
                "mass_err": diag["mass_err"],
                "energy_err": diag["energy_err"],
            }
        )
        if print_log:
            LOGGER.info(
                "[fully_coupled:%s] eval=%d  ||r||_inf=%.3e  ||r||_2=%.3e  X_CO2=%.3f  T_max=%.1f K  T_mean=%.1f  M_err=%.2e  E_err=%.2e",
                method_name, eval_counter, r_inf, r_l2, diag["X_CO2"], diag["T_max"], diag["T_mean"], diag["mass_err"], diag["energy_err"],
            )

    # --- root-finder options ---
    tol = float(grid.fully_coupled_tolerance)
    accept_threshold = float(getattr(grid, "fully_coupled_accept_residual_inf", 1.0e-3))
    max_it = int(grid.fully_coupled_max_iterations)
    if method == "hybr":
        opts: dict[str, float | int] = {"xtol": tol, "maxfev": max(max_it, 1)}
    elif method == "df-sane":
        opts = {"fatol": max(tol, accept_threshold), "maxfev": max(max_it, 1)}
    elif method == "krylov":
        # Aggressive Krylov defaults: Wolfe line search prevents stagnation
        # when the initial guess is not a fixed point of the fully coupled
        # residual; raised inner Krylov subspace
        # dimension allows progress on stiff hot-spot rows.
        opts = {
            "fatol": max(tol, accept_threshold),
            "maxiter": max(max_it, 1),
            "line_search": "wolfe",
            "jac_options": {"method": "lgmres", "inner_maxiter": 30, "inner_M": None},
        }
    elif method == "pseudo_transient":
        opts = {}
    else:
        opts = {"fatol": max(tol, accept_threshold), "maxiter": max(max_it, 1)}

    if print_log and method != "pseudo_transient":
        LOGGER.info(
            "[fully_coupled:%s] nonlinear solve setup: tol=%.3e  accept_residual_inf=%.3e  max_iterations=%d  options=%s",
            method_name,
            tol,
            accept_threshold,
            max_it,
            opts,
        )

    axial_continuation_steps = max(int(getattr(grid, "fully_coupled_continuation_steps", 1)), 1)
    source_continuation_steps = max(int(getattr(grid, "fully_coupled_source_continuation_steps", 1)), 1)
    if axial_continuation_steps == 1:
        axial_values = [1.0]
    else:
        axial_values = np.linspace(1.0 / axial_continuation_steps, 1.0, axial_continuation_steps).tolist()
    if source_continuation_steps == 1:
        source_values = [1.0]
    else:
        source_values = np.linspace(1.0 / source_continuation_steps, 1.0, source_continuation_steps).tolist()
    if source_continuation_steps > 1:
        continuation_values = [(1.0, float(source_scale)) for source_scale in source_values]
    else:
        continuation_values = [(float(axial_scale), 1.0) for axial_scale in axial_values]

    current_y = y0
    sol = None
    final_axial_scale = 1.0
    final_source_scale = 1.0
    final_continuation_stage = 0

    for continuation_index, (axial_scale, source_scale) in enumerate(continuation_values, start=1):
        outer_counter = 0
        best_outer_r_inf = float("inf")
        stale_outer_iterations = 0
        final_axial_scale = float(axial_scale)
        final_source_scale = float(source_scale)
        final_continuation_stage = int(continuation_index)

        if print_log and len(continuation_values) > 1:
            LOGGER.info(
                "[fully_coupled:%s] continuation %d/%d  axial_diffusion_scale=%.3f  source_scale=%.3f",
                method_name,
                continuation_index,
                len(continuation_values),
                float(axial_scale),
                float(source_scale),
            )

        initial_residual = _fully_coupled_residual(
            model,
            current_y * x_scale,
            scales,
            D_r,
            porosity_factor,
            axial_diffusion_scale=float(axial_scale),
            source_scale=float(source_scale),
        )
        if print_log:
            LOGGER.info(
                "[fully_coupled:%s] initial %s",
                method_name,
                _global_residual_block_report(model, initial_residual),
            )

        def tracked_residual(y_state: np.ndarray) -> np.ndarray:
            state = y_state * x_scale
            res = _fully_coupled_residual(
                model,
                state,
                scales,
                D_r,
                porosity_factor,
                axial_diffusion_scale=float(axial_scale),
                source_scale=float(source_scale),
            )
            _record(state, res, continuation_index, float(axial_scale), float(source_scale))
            return res

        def solve_pseudo_transient(y_start: np.ndarray):
            pseudo_dt = float(getattr(grid, "fully_coupled_pseudo_dt_initial", 1.0e-3))
            pseudo_dt_max = float(getattr(grid, "fully_coupled_pseudo_dt_max", 1.0e6))
            pseudo_dt_min = float(getattr(grid, "fully_coupled_pseudo_dt_min", 1.0e-8))
            pseudo_dt_growth = float(getattr(grid, "fully_coupled_pseudo_dt_growth", 1.5))
            pseudo_dt_shrink = float(getattr(grid, "fully_coupled_pseudo_dt_shrink", 0.25))
            pseudo_steps = max(int(getattr(grid, "fully_coupled_pseudo_steps", 200)), 1)
            pseudo_reject_patience = max(int(getattr(grid, "fully_coupled_pseudo_reject_patience", 6)), 1)
            pseudo_min_relative_improvement = float(
                getattr(grid, "fully_coupled_pseudo_min_relative_improvement", 1.0e-4)
            )
            pseudo_use_best_state_on_exit = bool(
                getattr(grid, "fully_coupled_pseudo_use_best_state_on_exit", True)
            )
            inner_max_iterations = max(int(getattr(grid, "fully_coupled_inner_max_iterations", 40)), 1)
            steady_tol = float(getattr(grid, "fully_coupled_residual_tolerance", tol))
            accept_threshold = float(getattr(grid, "fully_coupled_accept_residual_inf", 1.0e-3))
            backtracking_steps = max(int(getattr(grid, "fully_coupled_pseudo_backtracking_steps", 8)), 0)
            polish_enabled = bool(getattr(grid, "fully_coupled_pseudo_polish_on_stagnation", False))
            polish_max_iterations = max(
                int(getattr(grid, "fully_coupled_pseudo_polish_max_iterations", max(inner_max_iterations, max_it))),
                1,
            )
            pseudo_inner_method = str(getattr(grid, "fully_coupled_pseudo_inner_method", "krylov")).lower()

            y_old = np.asarray(y_start, dtype=float).copy()
            residual_old = tracked_residual(y_old)
            r_old = float(np.linalg.norm(residual_old, ord=np.inf))
            l2_old = float(np.linalg.norm(residual_old))
            best_residual = r_old
            best_y = y_old.copy()
            best_residual_vector = residual_old.copy()
            reject_steps = 0
            weak_improvement_steps = 0
            accepted_steps = 0
            stopped_on_plateau = False
            plateau_message = ""
            initial_r_inf = r_old
            target_tol = max(steady_tol, accept_threshold)
            diag = _compute_physics_diagnostics(model, y_old * x_scale)
            residual_history.append(
                {
                    "kind": "pseudo_transient_initial",
                    "continuation_stage": continuation_index,
                    "axial_diffusion_scale": float(axial_scale),
                    "source_scale": float(source_scale),
                    "pseudo_step": 0,
                    "pseudo_dt": pseudo_dt,
                    "residual_evaluation": eval_counter,
                    "residual_norm_inf": r_old,
                    "residual_norm_l2": l2_old,
                    "state_norm_l2": float(np.linalg.norm(y_old * x_scale)),
                    "inner_success": 1,
                    "accepted_alpha": 1.0,
                    "T_max": diag["T_max"],
                    "T_mean": diag["T_mean"],
                    "X_CO2": diag["X_CO2"],
                    "mass_err": diag["mass_err"],
                    "energy_err": diag["energy_err"],
                }
            )

            for pseudo_step_index in range(1, pseudo_steps + 1):
                if r_old <= target_tol:
                    message = (
                        f"pseudo-transient reached residual tolerance at step {pseudo_step_index - 1}: "
                        f"residual_inf={r_old:.3e}"
                    )
                    return SimpleNamespace(success=True, x=y_old, fun=residual_old, message=message)

                def pseudo_residual(y_new: np.ndarray) -> np.ndarray:
                    return tracked_residual(y_new) + (y_new - y_old) / pseudo_dt

                if pseudo_inner_method == "hybr":
                    inner_options: dict[str, float | int | dict[str, object]] = {
                        "xtol": tol,
                        "maxfev": max(inner_max_iterations, 1),
                    }
                elif pseudo_inner_method == "df-sane":
                    inner_options = {
                        "fatol": min(1.0e-8, 0.1 * max(r_old, 1.0e-12)),
                        "maxfev": max(inner_max_iterations, 1),
                    }
                else:
                    pseudo_inner_method = "krylov"
                    inner_options = {
                        "fatol": min(1.0e-8, 0.1 * max(r_old, 1.0e-12)),
                        "maxiter": max(inner_max_iterations, 1),
                        "line_search": "wolfe",
                        "jac_options": {"method": "lgmres", "inner_maxiter": 30, "inner_M": None},
                    }

                inner_solution = root(
                    pseudo_residual,
                    y_old,
                    method=pseudo_inner_method,
                    options=inner_options,
                )

                y_candidate = np.asarray(inner_solution.x, dtype=float)
                residual_candidate = tracked_residual(y_candidate)
                r_candidate = float(np.linalg.norm(residual_candidate, ord=np.inf))
                l2_candidate = float(np.linalg.norm(residual_candidate))
                accepted_candidate = False
                accepted_alpha = 1.0

                def relative_improvement(r_new: float, r_ref: float) -> float:
                    return (r_ref - r_new) / max(abs(r_ref), 1.0e-30)

                def is_residual_decrease(r_new: float, r_ref: float) -> bool:
                    if not np.isfinite(r_new) or not np.isfinite(r_ref):
                        return False
                    return r_new < r_ref

                def consider_candidate(
                    y_trial: np.ndarray,
                    residual_trial: np.ndarray,
                    r_trial: float,
                    l2_trial: float,
                    alpha: float,
                ) -> None:
                    nonlocal y_candidate, residual_candidate, r_candidate, l2_candidate, accepted_alpha
                    if not np.isfinite(r_trial):
                        return
                    if r_trial < r_candidate:
                        y_candidate = y_trial
                        residual_candidate = residual_trial
                        r_candidate = r_trial
                        l2_candidate = l2_trial
                        accepted_alpha = alpha

                if np.all(np.isfinite(y_candidate)):
                    step_direction = y_candidate - y_old
                    for backtrack_index in range(backtracking_steps):
                        alpha = 0.5 ** (backtrack_index + 1)
                        y_trial = y_old + alpha * step_direction
                        residual_trial = tracked_residual(y_trial)
                        r_trial = float(np.linalg.norm(residual_trial, ord=np.inf))
                        l2_trial = float(np.linalg.norm(residual_trial))
                        consider_candidate(y_trial, residual_trial, r_trial, l2_trial, alpha)

                if np.all(np.isfinite(residual_old)):
                    explicit_alphas = [16.0, 8.0, 4.0, 2.0, 1.0]
                    explicit_alphas.extend(0.5 ** index for index in range(1, backtracking_steps + 1))
                    for direction_sign in (-1.0, 1.0):
                        step_direction = direction_sign * pseudo_dt * residual_old
                        for alpha in explicit_alphas:
                            y_trial = y_old + alpha * step_direction
                            residual_trial = tracked_residual(y_trial)
                            r_trial = float(np.linalg.norm(residual_trial, ord=np.inf))
                            l2_trial = float(np.linalg.norm(residual_trial))
                            consider_candidate(y_trial, residual_trial, r_trial, l2_trial, direction_sign * alpha)

                if np.isfinite(r_candidate):
                    accepted_candidate = (
                        r_candidate <= target_tol
                        or is_residual_decrease(r_candidate, r_old)
                    )

                if accepted_candidate and np.isfinite(r_candidate) and r_candidate < r_old:
                    improvement = relative_improvement(r_candidate, r_old)
                    diag = _compute_physics_diagnostics(model, y_candidate * x_scale)
                    residual_history.append(
                        {
                            "kind": "pseudo_transient_step",
                            "continuation_stage": continuation_index,
                            "axial_diffusion_scale": float(axial_scale),
                            "source_scale": float(source_scale),
                            "pseudo_step": pseudo_step_index,
                            "pseudo_dt": pseudo_dt,
                            "residual_evaluation": eval_counter,
                            "residual_norm_inf": r_candidate,
                            "residual_norm_l2": l2_candidate,
                            "state_norm_l2": float(np.linalg.norm(y_candidate * x_scale)),
                            "inner_success": int(bool(inner_solution.success)),
                            "accepted_alpha": float(accepted_alpha),
                            "relative_improvement": float(improvement),
                            "T_max": diag["T_max"],
                            "T_mean": diag["T_mean"],
                            "X_CO2": diag["X_CO2"],
                            "mass_err": diag["mass_err"],
                            "energy_err": diag["energy_err"],
                        }
                    )
                    if r_candidate < best_residual:
                        best_residual = r_candidate
                        best_y = y_candidate.copy()
                        best_residual_vector = residual_candidate.copy()
                    y_old = y_candidate
                    residual_old = residual_candidate
                    r_old = r_candidate
                    l2_old = l2_candidate
                    accepted_steps += 1
                    reject_steps = 0
                    if r_old > target_tol and improvement < pseudo_min_relative_improvement:
                        weak_improvement_steps += 1
                    else:
                        weak_improvement_steps = 0
                    pseudo_dt = min(pseudo_dt * pseudo_dt_growth, pseudo_dt_max)
                    if print_log:
                        LOGGER.info(
                            "[fully_coupled:%s] pseudo step=%d accepted  r_inf=%.2e  dt=%.2e  alpha=%.2f  X_CO2=%.3f  T_max=%.1f  T_mean=%.1f  M_err=%.2e  E_err=%.2e",
                            method_name,
                            pseudo_step_index,
                            r_old,
                            pseudo_dt,
                            accepted_alpha,
                            diag["X_CO2"],
                            diag["T_max"],
                            diag["T_mean"],
                            diag["mass_err"],
                            diag["energy_err"],
                        )
                    if weak_improvement_steps >= pseudo_reject_patience:
                        stopped_on_plateau = True
                        plateau_message = (
                            f"pseudo-transient stopped early at step {pseudo_step_index}: "
                            f"residual improvements are below {pseudo_min_relative_improvement:.3e}; "
                            f"best_residual_inf={best_residual:.3e}; pseudo_dt={pseudo_dt:.3e}"
                        )
                        if print_log:
                            LOGGER.info("[fully_coupled:%s] %s", method_name, plateau_message)
                        break
                    continue

                reject_steps += 1
                pseudo_dt = max(pseudo_dt * pseudo_dt_shrink, pseudo_dt_min)
                if print_log:
                    LOGGER.info(
                        "[fully_coupled:%s] pseudo step=%d no-improve  residual_inf=%.3e  best=%.3e  pseudo_dt=%.3e  msg=%s",
                        method_name,
                        pseudo_step_index,
                        r_candidate,
                        best_residual,
                        pseudo_dt,
                        inner_solution.message if not inner_solution.success else "",
                    )

                if reject_steps >= pseudo_reject_patience:
                    stopped_on_plateau = True
                    plateau_message = (
                        f"pseudo-transient stopped early at step {pseudo_step_index}: "
                        f"residual no longer improves; best_residual_inf={best_residual:.3e}; "
                        f"pseudo_dt={pseudo_dt:.3e}"
                    )
                    if print_log:
                        LOGGER.info("[fully_coupled:%s] %s", method_name, plateau_message)
                    break

                if pseudo_dt <= pseudo_dt_min:
                    stopped_on_plateau = True
                    plateau_message = (
                        f"pseudo-transient stopped at minimum pseudo_dt={pseudo_dt_min:.3e}: "
                        f"best_residual_inf={best_residual:.3e}"
                    )
                    if print_log:
                        LOGGER.info("[fully_coupled:%s] %s", method_name, plateau_message)
                    break

            if pseudo_use_best_state_on_exit and best_residual < r_old:
                y_old = best_y.copy()
                residual_old = best_residual_vector.copy()
                r_old = best_residual
                l2_old = float(np.linalg.norm(residual_old))

            if polish_enabled and r_old > target_tol:
                polish_options = {
                    "fatol": min(target_tol, max(tol, 1.0e-12)),
                    "maxiter": polish_max_iterations,
                    "line_search": "wolfe",
                    "jac_options": {"method": "lgmres", "inner_maxiter": 40, "inner_M": None},
                }
                try:
                    polish_solution = root(
                        tracked_residual,
                        y_old,
                        method="krylov",
                        options=polish_options,
                    )
                    polish_residual = tracked_residual(np.asarray(polish_solution.x, dtype=float))
                    polish_r_inf = float(np.linalg.norm(polish_residual, ord=np.inf))
                    polish_l2 = float(np.linalg.norm(polish_residual))
                    diag = _compute_physics_diagnostics(model, np.asarray(polish_solution.x, dtype=float) * x_scale)
                    residual_history.append(
                        {
                            "kind": "pseudo_transient_polish",
                            "continuation_stage": continuation_index,
                            "axial_diffusion_scale": float(axial_scale),
                            "source_scale": float(source_scale),
                            "pseudo_step": pseudo_steps,
                            "pseudo_dt": pseudo_dt,
                            "residual_evaluation": eval_counter,
                            "residual_norm_inf": polish_r_inf,
                            "residual_norm_l2": polish_l2,
                            "state_norm_l2": float(np.linalg.norm(np.asarray(polish_solution.x) * x_scale)),
                            "inner_success": int(bool(polish_solution.success)),
                            "T_max": diag["T_max"],
                            "T_mean": diag["T_mean"],
                            "X_CO2": diag["X_CO2"],
                            "mass_err": diag["mass_err"],
                            "energy_err": diag["energy_err"],
                        }
                    )
                    if np.isfinite(polish_r_inf) and polish_r_inf < r_old:
                        y_old = np.asarray(polish_solution.x, dtype=float)
                        residual_old = polish_residual
                        r_old = polish_r_inf
                        l2_old = polish_l2
                        if r_old < best_residual:
                            best_residual = r_old
                            best_y = y_old.copy()
                            best_residual_vector = residual_old.copy()
                    if print_log:
                        LOGGER.info(
                            "[fully_coupled:%s] pseudo polish  residual_inf=%.3e  residual_l2=%.3e  success=%s",
                            method_name,
                            polish_r_inf,
                            polish_l2,
                            polish_solution.success,
                        )
                except Exception as exc:
                    if print_log:
                        LOGGER.info(
                            "[fully_coupled:%s] pseudo polish skipped after failure: %s",
                            method_name,
                            exc,
                        )

            plateau_after_improvement = (
                stopped_on_plateau
                and accepted_steps > 0
                and np.isfinite(r_old)
                and r_old < initial_r_inf
            )
            success = r_old <= target_tol or plateau_after_improvement
            final_y = y_old.copy()
            final_residual = residual_old.copy()
            final_r_inf = float(np.linalg.norm(final_residual, ord=np.inf))
            if plateau_message:
                message = f"{plateau_message}; final_residual_inf={final_r_inf:.3e}"
            else:
                message = (
                    f"pseudo-transient finished after {pseudo_steps} steps: residual_inf={final_r_inf:.3e}; "
                    f"best_residual_inf={best_residual:.3e}"
                )
            return SimpleNamespace(
                success=success,
                x=final_y,
                fun=final_residual,
                message=message,
                stopped_on_plateau=stopped_on_plateau,
                plateau_after_improvement=plateau_after_improvement,
                accepted_steps=accepted_steps,
                initial_residual_inf=initial_r_inf,
            )

        def outer_callback(y_state: np.ndarray, residual: np.ndarray) -> None:
            """Called after accepted outer nonlinear iterations."""
            nonlocal outer_counter, best_outer_r_inf, stale_outer_iterations

            state = y_state * x_scale
            outer_counter += 1
            r_inf = float(np.linalg.norm(residual, ord=np.inf))
            r_l2 = float(np.linalg.norm(residual))
            x_l2 = float(np.linalg.norm(state))

            if np.isfinite(r_inf):
                if not np.isfinite(best_outer_r_inf):
                    best_outer_r_inf = r_inf
                    stale_outer_iterations = 0
                else:
                    relative_improvement = (best_outer_r_inf - r_inf) / max(abs(best_outer_r_inf), 1.0e-30)
                    if r_inf < best_outer_r_inf and relative_improvement >= stagnation_rel_improvement:
                        best_outer_r_inf = r_inf
                        stale_outer_iterations = 0
                    else:
                        stale_outer_iterations += 1
            else:
                stale_outer_iterations += 1

            diag = _compute_physics_diagnostics(model, state)
            residual_history.append(
                {
                    "kind": "outer_iteration",
                    "continuation_stage": continuation_index,
                    "axial_diffusion_scale": float(axial_scale),
                    "source_scale": float(source_scale),
                    "outer_iteration": outer_counter,
                    "residual_evaluation": eval_counter,
                    "residual_norm_inf": r_inf,
                    "residual_norm_l2": r_l2,
                    "state_norm_l2": x_l2,
                    "T_max": diag["T_max"],
                    "T_mean": diag["T_mean"],
                    "X_CO2": diag["X_CO2"],
                    "mass_err": diag["mass_err"],
                    "energy_err": diag["energy_err"],
                }
            )

            if print_log:
                LOGGER.info(
                    "[fully_coupled:%s] outer=%d  eval=%d  ||r||_inf=%.3e  best=%.3e  stale=%d  X_CO2=%.3f  T_max=%.1f  T_mean=%.1f  M_err=%.2e  E_err=%.2e",
                    method_name,
                    outer_counter,
                    eval_counter,
                    r_inf,
                    best_outer_r_inf,
                    stale_outer_iterations,
                    diag["X_CO2"],
                    diag["T_max"],
                    diag["T_mean"],
                    diag["mass_err"],
                    diag["energy_err"],
                )

            if (
                stagnation_enabled
                and outer_counter >= stagnation_min_evals
                and stale_outer_iterations >= stagnation_patience
            ):
                raise _FullyCoupledStagnation(
                    f"[fully_coupled:{method_name}] stopped after {outer_counter} outer iterations "
                    f"and {eval_counter} residual evaluations: residual stagnated at "
                    f"||r||_inf={r_inf:.3e}; best={best_outer_r_inf:.3e}; "
                    f"patience={stagnation_patience}; "
                    f"required_relative_improvement={stagnation_rel_improvement:.1e}"
                )

        callback = None if method in {"hybr", "lm"} else outer_callback

        if method == "pseudo_transient":
            sol = solve_pseudo_transient(current_y)
        else:
            try:
                sol = root(
                    tracked_residual,
                    current_y,
                    method=grid.fully_coupled_method,
                    options=opts,
                    callback=callback,
                )
            except _FullyCoupledStagnation as exc:
                raise RuntimeError(str(exc)) from exc

        r_inf = float(np.linalg.norm(sol.fun, ord=np.inf)) if hasattr(sol, "fun") else float("nan")
        accept_threshold = float(getattr(grid, "fully_coupled_accept_residual_inf", 1.0e-3))
        plateau_after_improvement = bool(getattr(sol, "plateau_after_improvement", False))
        stage_accepted = (
            np.isfinite(r_inf)
            and (r_inf <= accept_threshold or (method == "pseudo_transient" and plateau_after_improvement))
        )
        if not stage_accepted:
            if print_log and hasattr(sol, "fun"):
                LOGGER.info(
                    "[fully_coupled:%s] final %s",
                    method_name,
                    _global_residual_block_report(model, sol.fun),
                )
            raise RuntimeError(
                f"[fully_coupled] continuation stage {continuation_index}/{len(continuation_values)} "
                f"failed at axial_diffusion_scale={axial_scale:.3f}, source_scale={source_scale:.3f}: "
                f"{sol.message}; residual_inf={r_inf:.3e}"
            )

        current_y = sol.x
        if method == "pseudo_transient" and plateau_after_improvement and r_inf > accept_threshold and print_log:
            LOGGER.info(
                "[fully_coupled:%s] keeping plateaued state at continuation stage %d/%d  "
                "||r||_inf=%.3e > %.3e after %d accepted pseudo steps",
                method_name,
                continuation_index,
                len(continuation_values),
                r_inf,
                accept_threshold,
                int(getattr(sol, "accepted_steps", 0)),
            )
        if method == "pseudo_transient" and plateau_after_improvement:
            if print_log:
                LOGGER.info(
                    "[fully_coupled:%s] exiting continuation ramp after stage %d/%d and saving best plateaued state",
                    method_name,
                    continuation_index,
                    len(continuation_values),
                )
            break

    # ensure final evaluation is recorded
    if sol is not None and hasattr(sol, "fun") and hasattr(sol, "x"):
        if not residual_history or residual_history[-1]["residual_evaluation"] != eval_counter:
            diag = _compute_physics_diagnostics(model, sol.x * x_scale)
            residual_history.append(
                {
                    "kind": "final",
                    "continuation_stage": final_continuation_stage,
                    "axial_diffusion_scale": final_axial_scale,
                    "source_scale": final_source_scale,
                    "residual_evaluation": eval_counter,
                    "residual_norm_inf": float(np.linalg.norm(sol.fun, ord=np.inf)),
                    "residual_norm_l2": float(np.linalg.norm(sol.fun)),
                    "state_norm_l2": float(np.linalg.norm(sol.x * x_scale)),
                    "T_max": diag["T_max"],
                    "T_mean": diag["T_mean"],
                    "X_CO2": diag["X_CO2"],
                    "mass_err": diag["mass_err"],
                    "energy_err": diag["energy_err"],
                }
            )

    if sol is None:
        raise RuntimeError("[fully_coupled] solver did not execute any continuation stage")

    r_inf = float(np.linalg.norm(sol.fun, ord=np.inf)) if hasattr(sol, "fun") else float("nan")
    effective_nfev = int(eval_counter)
    if effective_nfev <= 0:
        effective_nfev = eval_counter

    accept_threshold = float(getattr(grid, "fully_coupled_accept_residual_inf", 1.0e-3))
    plateau_after_improvement = bool(getattr(sol, "plateau_after_improvement", False))
    accepted = np.isfinite(r_inf) and (
        r_inf <= accept_threshold or (method == "pseudo_transient" and plateau_after_improvement)
    )

    if not accepted:
        if print_log:
            LOGGER.info(
                "[fully_coupled:%s] FAILED  nfev=%d  ||r||_inf=%.3e  msg=%s",
                method_name, effective_nfev, r_inf, sol.message,
            )
        raise RuntimeError(
            f"[fully_coupled] solver failed after {effective_nfev} evaluations: "
            f"{sol.message}; residual_inf={r_inf:.3e}"
        )
    if method == "pseudo_transient" and plateau_after_improvement and r_inf > accept_threshold and print_log:
        LOGGER.info(
            "[fully_coupled:%s] accepted plateaued best state  nfev=%d  ||r||_inf=%.3e > %.3e",
            method_name, effective_nfev, r_inf, accept_threshold,
        )
    elif (not sol.success) and print_log:
        LOGGER.info(
            "[fully_coupled:%s] accepted near-converged  nfev=%d  ||r||_inf=%.3e <= %.3e",
            method_name, effective_nfev, r_inf, accept_threshold,
        )
    if print_log:
        LOGGER.info(
            "[fully_coupled:%s] done  nfev=%d  final ||r||_inf=%.3e",
            method_name, effective_nfev, r_inf,
        )

    # --- extract and reshape solution ---
    final_x = sol.x * x_scale
    concentrations, temperature, pressure, total_flow = _unpack_global_state(
        model, final_x, smooth_floors=True
    )
    concentration_history = [concentrations[:, zi, :].copy() for zi in range(grid.Nz + 1)]
    temperature_history = [temperature[zi].copy() for zi in range(grid.Nz + 1)]
    pressure_history = [float(pressure[zi]) for zi in range(grid.Nz + 1)]
    total_flow_history = [float(total_flow[zi]) for zi in range(grid.Nz + 1)]
    rate_history, heat_history = [], []
    for zi in range(grid.Nz + 1):
        rates, _, heat = model.cell_reaction_terms(
            concentrations[:, zi, :], temperature[zi], float(pressure[zi])
        )
        rate_history.append(rates.copy())
        heat_history.append(heat.copy())

    numerical_diagnostics = _build_diagnostics(
        model, z,
        concentration_history, temperature_history,
        pressure_history, total_flow_history,
        D_r,
        rate_history, heat_history,
        effective_nfev,
    )
    result = build_full_chemistry_2d_result(
        model=model, result_type=result_type, z_m=z,
        concentration_history=concentration_history,
        temperature_history=temperature_history,
        pressure_history=pressure_history,
        total_flow_history=total_flow_history,
        rate_history=rate_history,
        heat_history=heat_history,
    )
    object.__setattr__(result, "numerical_diagnostics", numerical_diagnostics)
    object.__setattr__(result, "fully_coupled_residual_history", residual_history)
    object.__setattr__(result, "fully_coupled_residual_log_every_nfev", int(log_every))
    object.__setattr__(result, "fully_coupled_residual_evaluations", int(eval_counter))
    object.__setattr__(result, "fully_coupled_stopped_on_plateau", bool(getattr(sol, "stopped_on_plateau", False)))
    object.__setattr__(result, "fully_coupled_plateau_after_improvement", bool(getattr(sol, "plateau_after_improvement", False)))
    object.__setattr__(result, "fully_coupled_final_axial_diffusion_scale", float(final_axial_scale))
    object.__setattr__(result, "fully_coupled_final_source_scale", float(final_source_scale))
    return result


__all__ = ["solve_fully_coupled"]
