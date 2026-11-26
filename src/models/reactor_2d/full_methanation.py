from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Sequence

import numpy as np

from ...numerics.grids import RadialGrid
from ...numerics.postprocessing import area_average
from ...numerics.differentiation.algo_mode_ops import AlgoModeOpsMixin
from ...physics.transport import CatalystGeometry, HeatTransferConfig, PackedBedGeometry, PackedBedTransport
from ..reactor_1d.steady_methanation import Steady1DInlet
from ...chemistry import MethanationKinetics, MethanationKineticsConfig, SpeciesCatalog
from ...chemistry.reaction_terms_2d import Reactor2DReactionTermsMixin
from ..reactor_config import MethanationReactorParams
from .config_defaults import build_numerics_groups_from_flat
from .initialization_profiles import Reactor2DInitializationMixin
from .numerics_config import (
    TwoDBasicNumerics,
    TwoDCinfNumerics,
    TwoDCoupledLayerNumerics,
    TwoDFullyCoupledInitializationNumerics,
    TwoDFullyCoupledLoggingNumerics,
    TwoDFullyCoupledNumerics,
    TwoDFullyCoupledPseudoTransientNumerics,
    TwoDFullyCoupledStagnationNumerics,
    TwoDMethodOfLinesNumerics,
    TwoDTransientMolNumerics,
    TwoDPhysicalFloorsNumerics,
    TwoDSolverNumerics,
    TwoDTransportNumerics,
)


@dataclass(frozen=True, init=False)
class FullChemistry2DConfig:
    basic: TwoDBasicNumerics = field(default_factory=TwoDBasicNumerics)
    transport: TwoDTransportNumerics = field(default_factory=TwoDTransportNumerics)
    floors: TwoDPhysicalFloorsNumerics = field(default_factory=TwoDPhysicalFloorsNumerics)
    solver: TwoDSolverNumerics = field(default_factory=TwoDSolverNumerics)

    def __init__(
        self,
        basic: TwoDBasicNumerics | None = None,
        transport: TwoDTransportNumerics | None = None,
        floors: TwoDPhysicalFloorsNumerics | None = None,
        solver: TwoDSolverNumerics | None = None,
        **flat_overrides,
    ):
        if flat_overrides:
            if any(item is not None for item in (basic, transport, floors, solver)):
                raise TypeError("Use either nested numerics groups or flat overrides, not both")
            nested = type(self).from_flat(**flat_overrides)
            object.__setattr__(self, "basic", nested.basic)
            object.__setattr__(self, "transport", nested.transport)
            object.__setattr__(self, "floors", nested.floors)
            object.__setattr__(self, "solver", nested.solver)
            return

        object.__setattr__(self, "basic", basic or TwoDBasicNumerics())
        object.__setattr__(self, "transport", transport or TwoDTransportNumerics())
        object.__setattr__(self, "floors", floors or TwoDPhysicalFloorsNumerics())
        object.__setattr__(self, "solver", solver or TwoDSolverNumerics())

    def __getattr__(self, name: str):
        groups = (
            self.basic,
            self.transport,
            self.floors,
            self.solver,
            self.solver.method_of_lines,
            self.solver.transient_mol,
            self.solver.fully_coupled,
            self.solver.fully_coupled.initialization,
            self.solver.fully_coupled.pseudo_transient,
            self.solver.fully_coupled.stagnation,
            self.solver.fully_coupled.logging,
            self.solver.coupled_layer,
            self.solver.cinf,
        )
        alias_map = {
            "fully_coupled_method": ("solver.fully_coupled", "method"),
            "fully_coupled_tolerance": ("solver.fully_coupled", "tolerance"),
            "fully_coupled_accept_residual_inf": ("solver.fully_coupled", "accept_residual_inf"),
            "fully_coupled_max_iterations": ("solver.fully_coupled", "max_iterations"),
        }

        if name in alias_map:
            path, leaf = alias_map[name]
            obj = self
            for part in path.split("."):
                obj = getattr(obj, part)
            return getattr(obj, leaf)

        for group in groups:
            if hasattr(group, name):
                return getattr(group, name)

        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")

    @classmethod
    def from_flat(
        cls,
        **flat_values,
    ) -> "FullChemistry2DConfig":
        basic, transport, floors, solver = build_numerics_groups_from_flat(flat_values)
        return cls(
            basic=basic,
            transport=transport,
            floors=floors,
            solver=solver,
        )


@dataclass(frozen=True)
class FullChemistry2DInputs:
    inlet: Steady1DInlet
    geometry: PackedBedGeometry
    catalyst: CatalystGeometry
    heat_transfer: HeatTransferConfig
    kinetics: MethanationKineticsConfig
    grid: FullChemistry2DConfig = FullChemistry2DConfig()


@dataclass(frozen=True)
class FullChemistry2DResult:
    z_m: np.ndarray
    r_m: np.ndarray
    temperature_K: np.ndarray
    pressure_bar: np.ndarray
    concentration_mol_m3: Dict[str, np.ndarray]
    mole_fraction: Dict[str, np.ndarray]
    local_conversion_CO2: np.ndarray
    area_mean_temperature_K: np.ndarray
    area_mean_mole_fraction: Dict[str, np.ndarray]
    area_mean_concentration_mol_m3: Dict[str, np.ndarray]
    conversion_CO2: np.ndarray
    methane_selectivity: np.ndarray
    reaction_rate_mol_m3_s: np.ndarray
    heat_release_W_m3: np.ndarray
    total_molar_flow_mol_s: np.ndarray
    algorithm_mode: str
    numerical_diagnostics: object | None = None


class FullChemistry2DReactorModel(
    AlgoModeOpsMixin,
    Reactor2DInitializationMixin,
    Reactor2DReactionTermsMixin,
):
    """Full-chemistry 2D axisymmetric methanation reactor model.

    The model solves radial profiles of CO2, H2, CH4, H2O, N2 and temperature
    while marching axially with fixed finite-volume layers.  It uses the same
    NASA-polynomial thermochemistry, reversible methanation kinetics, Ergun
    pressure drop, and packed-bed heat-transfer blocks as the stiff 1D model.

    `algorithm_mode` is interpreted at the algorithmic-operator level.  In
    `cinf` mode, guards such as positive floors, max/min, branch-like selection,
    and protected divisions are routed through smooth AlgoNet-style operators.
    In `normal` mode the corresponding discrete operators are used.
    The standard solver types keep their adaptive SciPy algorithms unchanged;
    the `cinf_*` solver types route through a separate fixed-topology solver
    package that replaces adaptive control flow with static unrolls and smooth
    mixtures.
    """

    species_order: Sequence[str] = ("CO2", "H2", "CH4", "H2O", "N2")
    stoichiometric_vector = np.asarray([-1.0, -4.0, 1.0, 2.0, 0.0], dtype=float)

    def __init__(self, inputs: FullChemistry2DInputs, catalog: SpeciesCatalog | None = None):
        self.inputs = inputs
        self.catalog = catalog or SpeciesCatalog.methanation()
        self.kinetics = MethanationKinetics(self.catalog, inputs.kinetics)
        stretch = float(inputs.grid.radial_stretch_power)
        if stretch != 1.0 and inputs.grid.solver_type != "transient_mol":
            raise ValueError("Nonuniform radial grid currently supports transient_mol only")
        self.radial_grid = RadialGrid.wall_stretched(inputs.grid.Nr, inputs.geometry.radius_m, stretch)
        self.weights = self.radial_grid.area_weights
        # Pre-cache floor beta values to avoid repeated computation in cinf mode
        # (which calls concentration_floor_beta() ~1000s of times per solver run)
        self._concentration_floor_beta_cached = (
            1.0 / max(100.0 * inputs.grid.concentration_floor_mol_per_m3, 1e-30)
        )

    @classmethod
    def from_reactor_params(
        cls,
        reactor_params: MethanationReactorParams,
        length_m: float,
        diameter_m: float,
        config_2d: FullChemistry2DConfig | None = None,
        **grid_overrides,
    ) -> "FullChemistry2DReactorModel":
        if config_2d is not None and grid_overrides:
            raise TypeError("Pass either `config_2d` or flat grid overrides, not both")
        if config_2d is None:
            config_2d = FullChemistry2DConfig.from_flat(**grid_overrides)

        inlet = Steady1DInlet(
            pressure_Pa=reactor_params.P0,
            temperature_K=reactor_params.T0,
            total_molar_flow_mol_per_s=reactor_params.Ftot0,
            mole_fractions=reactor_params.inlet_mole_fractions(),
        )
        geometry = PackedBedGeometry(
            length_m=length_m,
            diameter_m=diameter_m,
            particle_diameter_m=reactor_params.dp,
            bed_porosity=reactor_params.eps_bed,
        )
        catalyst = CatalystGeometry(catalyst_density_kg_per_m3=reactor_params.catalyst_density_kg_per_m3)
        heat_transfer = HeatTransferConfig(
            wall_temperature_K=reactor_params.T_cool,
            wall_heat_transfer_W_per_m2_K=reactor_params.h_wall,
        )
        kinetics = MethanationKineticsConfig(
            k0_mol_per_m3_s_atm_order=reactor_params.k0_mol_per_m3_s_atm_order,
            activation_energy_J_per_mol=reactor_params.activation_energy_J_per_mol,
            reaction_order=reactor_params.reaction_order,
            catalyst_density_kg_per_m3=catalyst.catalyst_density_kg_per_m3,
            effectiveness_factor=1.0,
            reversible=bool(getattr(reactor_params, "reversible", True)),
            model_name=getattr(reactor_params, "kinetics_model_name", "project_default"),
            zhang_apply_author_scaling=bool(getattr(reactor_params, "zhang_apply_author_scaling", True)),
            zhang_temperature_override_K=getattr(reactor_params, "zhang_temperature_override_K", None),
        )
        return cls(FullChemistry2DInputs(inlet, geometry, catalyst, heat_transfer, kinetics, config_2d))

    def bulk_mole_fractions(self, concentrations: np.ndarray) -> Dict[str, float]:
        mean_concentrations = [
            area_average(concentrations[index], self.weights)
            for index, _name in enumerate(self.species_order)
        ]
        total = self.floor_concentration(sum(mean_concentrations))
        return {
            name: float(self.safe_divide(mean_concentrations[index], total))
            for index, name in enumerate(self.species_order)
        }

    def solve(self) -> FullChemistry2DResult:
        """Dispatch to the configured 2-D axial solver.

        solver_type options
        -------------------
        "method_of_lines"
            src/models/reactor_2d/solvers/method_of_lines.py
            Recasts the steady PDE as an IVP in z and integrates with BDF.
            Best for moderate stiffness; adaptive step halving on underflow.

        "transient_mol"
            src/models/reactor_2d/solvers/transient/solver.py
            Full 2D spatial discretization followed by integration
            in physical time t [s].

        "coupled_layer"
            src/models/reactor_2d/solvers/coupled_layer.py
            Advances one implicit slab at a time (Newton per layer).
            Proactive inner substeps on rate-explosion; reactive bisection on
            Newton divergence.

        "fully_coupled"
            src/models/reactor_2d/solvers/fully_coupled.py
            Solves all Nz+1 nodes simultaneously as one large nonlinear system.
            Includes axial diffusion terms absent from the other two solvers.
            Optionally warm-starts from a method_of_lines initial guess.

        "cinf_method_of_lines", "cinf_coupled_layer", "cinf_fully_coupled"
            src/models/reactor_2d/cinf_solvers/*.py
            Fixed-topology alternatives: no adaptive IVP/root solver, no
            convergence-dependent stopping branch, and smooth mixtures for
            integer-like adaptive choices.
        """
        solver_type = self.inputs.grid.solver_type
        if solver_type == "transient_mol":
            if self.inputs.grid.algorithm_mode != "normal":
                raise ValueError("transient_mol requires algorithm_mode='normal' in the first implementation")
            from .solvers.transient.solver import solve_transient_mol
            return solve_transient_mol(self)
        if solver_type == "cinf_fully_coupled":
            from .cinf_solvers.fully_coupled import solve_cinf_fully_coupled
            return solve_cinf_fully_coupled(self, FullChemistry2DResult)
        if solver_type == "cinf_coupled_layer":
            from .cinf_solvers.coupled_layer import solve_cinf_coupled_layer
            return solve_cinf_coupled_layer(self, FullChemistry2DResult)
        if solver_type == "cinf_method_of_lines":
            from .cinf_solvers.method_of_lines import solve_cinf_method_of_lines
            return solve_cinf_method_of_lines(self, FullChemistry2DResult)
        if solver_type == "fully_coupled":
            from .solvers.fully_coupled import solve_fully_coupled
            return solve_fully_coupled(self, FullChemistry2DResult)
        if solver_type == "coupled_layer":
            from .solvers.coupled_layer import solve_coupled_layer
            return solve_coupled_layer(self, FullChemistry2DResult)
        if solver_type == "method_of_lines":
            from .solvers.method_of_lines import solve_method_of_lines
            return solve_method_of_lines(self, FullChemistry2DResult)
        raise ValueError(
            f"Unknown solver_type '{solver_type}'. "
            "Must be 'transient_mol', 'method_of_lines', 'coupled_layer', 'fully_coupled', "
            "'cinf_method_of_lines', 'cinf_coupled_layer', or 'cinf_fully_coupled'."
        )
