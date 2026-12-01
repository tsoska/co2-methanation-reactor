# Consolidated Numerical Methods and Solvers

This document is the implementation-facing reference for how each solver mode in the repository discretizes and solves the reactor equations.

It is intentionally detailed and ties equations to code paths and pseudocode.

---

## 1) Common 2D Axisymmetric Steady Formulation

The 2D model is steady and axisymmetric with axial coordinate $z$ and radial coordinate $r$.

Unknown fields stored per axial station:

- $C_i(z,r)$ for species `CO2, H2, CH4, H2O, N2`,
- $T(z,r)$,
- bulk $P(z)$,
- bulk total molar flow $F(z)$.

The hybrid structure is:

- radial transport resolved as fields,
- pressure and total flow updated as bulk axial variables.

### 1.1 Species structure

The species equation structure is solver-dependent in this codebase:

- `method_of_lines` (ODE in $z$):

$$
\frac{dC_i}{dz}
=
\frac{\mathcal{L}_r(C_i) + \nu_i\,r_{rxn}(C,T)\,(1-\varepsilon_b)}{u}
$$

- `coupled_layer` (nonlinear implicit axial step residual):

$$
\frac{u^{n+1}C_i^{n+1}-u^nC_i^n}{\Delta z}
-
\mathcal{L}_r(C_i^{n+1})
-
\nu_i\,r_{rxn}^{n+1}(1-\varepsilon_b)
=0
$$

- `global_fvm` (global residual over all axial nodes):

$$
\nabla_z\!\left(uC_i\right)
-
D_{z,i}\,\partial_{zz}C_i
-
\mathcal{L}_r(C_i)
-
\nu_i\,r_{rxn}(1-\varepsilon_b)
=0
$$

where $\nu_i$ is the stoichiometric coefficient, $\mathcal{L}_r$ is the radial diffusion operator, and the axial operators are discretized in code as backward-flux divergence (and axial Laplacian in `global_fvm`).

### 1.2 Energy structure

$$
\frac{\rho c_p u}{\Delta z} T^{n+1} - \mathcal{L}_{r,T}(T^{n+1})
=
\frac{\rho c_p u}{\Delta z} T^n + S_{wall} + S_{rxn,heat}
$$

with radial conduction + wall source from thermal operator assembly and reaction heat from local kinetics + enthalpy.

### 1.3 Pressure and total flow

Pressure and total flow are not radial PDE fields:

- pressure gradient from Ergun relation,
- flow source from area-averaged stoichiometric production/consumption.

Bulk total-flow source helper is implemented in `src/models/reactor_2d/equations.py` as `total_flow_source_per_volume(...)`.

---

## 2) Shared Numerical Building Blocks

### 2.1 Radial operators and averaging

Core reusable components:

- radial grids and area weights,
- area-averaging and bulk mole-fraction extraction,
- radial diffusion/conduction operators with axisymmetric geometry and wall terms.

### 2.2 Positivity floors

State unpacking and update stages use floor handling (`cinf` or `hard`) to prevent non-physical values and improve nonlinear robustness.

---

## 3) Solver Mode A: 2D `method_of_lines`

### 3.1 Code path

- Entry: `src/models/reactor_2d/full_methanation.py` -> `solve_full_chemistry_2d(...)`
- Core implementation: `src/models/reactor_2d/axial_marcher.py` -> `solve_full_chemistry_2d(...)`
- Integrator: `scipy.integrate.solve_ivp`

### 3.2 Numerical idea

Build one large ODE in $z$ for flattened state

$$
y(z)=[C_1,\ldots,C_5,T,P,F]
$$

with RHS assembled from:

- radial diffusion/conduction matrix actions,
- local reaction source terms,
- Ergun pressure derivative,
- total-flow source.

### 3.3 Implementation pseudocode

```text
function solve_full_chemistry_2d(model):
	build z-grid
	build species radial diffusion operator
	set initial profiles and flatten state

	def rhs(z, state):
		unpack -> (C, T, P, F) with floors
		compute (u, properties) from bulk averaged state
		build thermal radial operator at current node
		evaluate local reaction rates + heat release

		for each species i:
			dC_i/dz = (Lr_species @ C_i + nu_i * rate * (1-eps_bed)) / u

		dT/dz = (LrT @ T + wall_source + heat_release) / (rho*cp*u)
		dP/dz = Ergun(...)
		dF/dz = total_flow_source_per_volume(...) * area

		return flattened derivative

	integrate with solve_ivp(method=BDF/Radau/...)
	unpack all z-nodes, recompute rates/heat for postprocess
	build diagnostics and result object
```

### 3.4 Practical behavior

- Strongly coupled stiff behavior can trigger step underflow (`Required step size is less than spacing between numbers`) for hard settings.
- Workflow policy is strict for selected smoothing mode; optional comparison mode may be treated best-effort in orchestration.

---

## 4) Solver Mode B: 2D `coupled_layer`

### 4.1 Code path

- Core implementation: `src/models/reactor_2d/axial_marcher.py` -> `solve_full_chemistry_2d_coupled_layer(...)`
- Nonlinear layer solve: SciPy `root(..., method='hybr')`

### 4.2 Numerical idea

Advance one axial slab at a time. For each slab, solve a nonlinear implicit residual system for next-layer fields.

Residual structure combines:

- species advection increment,
- radial diffusion,
- reaction source,
- energy advection increment,
- radial conduction + wall source,
- reaction heat,
- pressure-drop consistency,
- total-flow consistency.

### 4.3 Implementation pseudocode

```text
function solve_full_chemistry_2d_coupled_layer(model):
	initialize histories from inlet profiles

	def solve_step(prev_state, dz):
		build predictor state using previous velocity/properties
		define residual(current_state):
			unpack with floors
			compute current transport + kinetics
			build species residuals (advection - radial - source)
			build temperature residual (heat flux - radial - heat_release)
			build pressure residual via Ergun consistency
			build total-flow residual via source consistency
			return flattened residual (scaled)

		solution = root(residual, initial_guess, method='hybr')
		if failed and residual too large:
			split dz into two half-steps recursively (up to depth limit)
		return accepted state

	for each layer k:
		state_{k+1} = solve_step(state_k, dz)
		append histories and diagnostics terms

	build final result from histories
```

### 4.4 Robustness feature

If a layer solve fails, the step is split recursively into two half-steps. This acts as adaptive stabilization for difficult nonlinear regions.

---

## 5) Solver Mode C: 2D `global_fvm`

### 5.1 Code path

- Core implementation: `src/models/reactor_2d/global_fvm.py` -> `solve_full_chemistry_2d_global_fvm(...)`
- Residual assembly: `_finite_volume_residual_impl(...)`
- Nonlinear solver: SciPy `root` with method-dependent options.

### 5.2 Numerical idea

Solve all axial nodes simultaneously as one global nonlinear system.

State packs all unknowns:

$$
x=[C_i(z_j,r_k),\ T(z_j,r_k),\ P(z_j),\ F(z_j)]
$$

Residual includes:

- inlet boundary constraints at $z=0$,
- backward axial flux divergence terms,
- axial diffusion terms,
- radial operator terms,
- chemistry sources,
- pressure and flow evolution constraints.

### 5.3 Implementation pseudocode

```text
function solve_full_chemistry_2d_global_fvm(model):
	compute scales for residual normalization
	initialize state (optionally from MOL initial guess)

	def residual(state):
		unpack (C, T, P, F) with floors
		enforce inlet residual at z=0

		for each axial node z_j:
			compute velocity/properties
			evaluate rates and heat_release
			precompute radial thermal terms and pressure gradient

		for each interior node z_j:
			for each species i:
				rC = backward_flux_div
				   - axial_diffusion
				   - radial_diffusion
				   - reaction_source
			rT = heat_flux_div - axial_heat_diff - radial_heat_term - heat_release
			rP = axial pressure difference - Ergun term
			rF = axial flow difference - flow source term

		return packed residual

	run root(method=hybr/krylov/df-sane/...)
	track residual history and log every N evaluations
	accept exact convergence or near-converged residual threshold if configured
	unpack converged fields and postprocess histories/diagnostics
```

### 5.4 Method-specific root options

`global_fvm.py` chooses solver options by method to avoid SciPy option mismatch:

- `hybr`: `xtol`, `maxfev`
- `df-sane`: `fatol`, `maxfev`
- others (e.g., `krylov`, `broyden1`): `fatol`, `maxiter`

### 5.5 Residual diagnostics

Residual snapshots include:

- evaluation counter,
- $\|r\|_\infty$,
- $\|r\|_2$,
- $\|x\|_2$.

These are persisted to result metadata/CSV/plot via workflow output gating.

## 6) Fixed-Topology C∞ Solver Family

The C∞ implementation is not just `algorithm_mode="cinf"` on the normal SciPy
solvers.  It is a separate solver package:

- package: `src/models/reactor_2d/cinf_solvers/`
- dispatch: `src/models/reactor_2d/full_methanation.py` -> `FullChemistry2DReactorModel.solve()`
- workflow selection: `src/main/workflow.py` -> `_two_d_solver_type_for_algorithm_mode(...)`

The normal solver names and C∞ solver names are intentionally different:

| Algorithm mode | Solver family | Actual `solver_type` |
| --- | --- | --- |
| `hard` / normal | method of lines | `method_of_lines` |
| `cinf` | method of lines | `cinf_method_of_lines` |
| `hard` / normal | coupled layer | `coupled_layer` |
| `cinf` | coupled layer | `cinf_coupled_layer` |
| `hard` / normal | global FVM | `global_fvm` |
| `cinf` | global FVM | `cinf_global_fvm` |

### 6.1 What “C∞ solver” means here

The goal is an AlgoNet-style fixed computational graph for the solver map.
Data-dependent algorithm decisions are replaced by smooth or fixed-topology
alternatives:

- adaptive IVP solver calls are replaced by fixed RK4 unrolls,
- root-solver success/failure branches are replaced by fixed regularized Newton updates,
- recursive bisection / variable substep counts are replaced by evaluating a fixed candidate bank and mixing candidates with smooth weights,
- hard guards such as `max`, floors, clips, and protected divisions are replaced by smooth primitives,
- fixed Python `for` loops are used only as static topology, not convergence-dependent loops.

This distinction matters: a normal solver with smooth positivity floors is not
the same as the C∞ solver.  The C∞ path is selected by `solver_type` values
beginning with `cinf_`.

### 6.2 Smooth primitives

Core primitives live in `src/models/reactor_2d/cinf_solvers/smooth_primitives.py`:

- `sigmoid(...)`: tanh-based smooth gate replacing a hard condition,
- `smooth_if(...)`: smooth branch blend,
- `softplus(...)` and `smooth_floor(...)`: C∞ lower floors,
- `smooth_abs(...)`: differentiable absolute-value surrogate,
- `smooth_max2(...)`, `smooth_min2(...)`, `smooth_clip(...)`: smooth guard operations,
- `safe_smooth_divide(...)`: division with smooth denominator magnitude floor,
- `soft_integer_weights(...)`: smooth weights over a fixed bank of integer candidates,
- `smooth_substep_desire(...)`: continuous proxy for adaptive substep desire,
- `smooth_while_unroll(...)`: fixed unroll for WHILE-like logic without data-dependent `break`.

These primitives avoid using hard `np.where` or hard `max` in the differentiable
primitive definitions.  They are used by the C∞ solvers and shared C∞ utilities.

### 6.3 Shared C∞ solver utilities

Shared logic lives in `src/models/reactor_2d/cinf_solvers/_shared.py`:

- state flatten/unpack helpers for $(C,T,P,F)$,
- local transport-state construction,
- radial species diffusion operator $K_r^D$,
- radial thermal conduction operator $K_r^T T + b_r^T$,
- finite-difference Jacobian builder with fixed evaluation pattern,
- regularized Gauss-Newton update,
- diagnostics and state-mixture helpers.

The finite-difference Jacobian is expensive but fixed-topology: each Newton
update evaluates the same perturbation pattern for a given mesh size.

### 6.4 `cinf_method_of_lines`

Implementation: `src/models/reactor_2d/cinf_solvers/method_of_lines.py`

Normal `method_of_lines` uses `scipy.integrate.solve_ivp`.  The C∞ method-of-lines
solver replaces that adaptive integrator with a fixed RK4 unroll:

```text
function solve_cinf_method_of_lines(model):
	build fixed axial grid
	build radial species diffusion operator
	pack inlet state

	for each axial layer k = 0..Nz-1:          # static topology
		for each microstep m = 1..M:             # static topology
			state = RK4_step(rhs, state, dz/M)
		append state to histories

	postprocess histories and diagnostics
```

Config knobs:

- `fixed_rk_substeps_per_layer` on `FullChemistry2DConfig`,
- workflow alias `two_d_fixed_rk_substeps_per_layer` on `NumericsConfig`.

Result metadata includes `cinf_solver="fixed_rk4_method_of_lines"` and the
fixed RHS evaluation count.

### 6.5 `cinf_coupled_layer`

Implementation: `src/models/reactor_2d/cinf_solvers/coupled_layer.py`

Normal `coupled_layer` uses nonlinear root solves plus adaptive split/retry
logic.  The C∞ coupled-layer solver replaces this with:

- a fixed number of regularized Gauss-Newton updates per slab,
- a fixed bank of candidate substep counts from `1..max_inner_substeps`,
- smooth weights over that candidate bank,
- smooth mixture of the candidate final states.

Conceptually:

```text
function solve_cinf_coupled_layer(model):
	for each axial layer:
		compute smooth desire for substeps
		for n_sub in [1, 2, ..., max_inner_substeps]:
			candidate = advance using exactly n_sub fixed substeps
			within each substep, run exactly fixed_newton_steps updates
		weights = soft_integer_weights(desire, candidate_substeps)
		state_next = weighted mixture of all candidates
```

Config knobs:

- `fixed_newton_steps`,
- `cinf_newton_damping`,
- `cinf_lm_regularization`,
- `cinf_finite_difference_step`,
- `max_inner_substeps` for the size of the candidate bank.

Result metadata includes `cinf_solver="fixed_newton_coupled_layer_soft_substeps"`.

### 6.6 `cinf_global_fvm`

Implementation: `src/models/reactor_2d/cinf_solvers/global_fvm.py`

Normal `global_fvm` calls SciPy nonlinear root methods and accepts/rejects based
on convergence branches.  The C∞ global FVM solver keeps the global residual but
uses a fixed number of regularized Gauss-Newton / Levenberg-Marquardt updates:

```text
function solve_cinf_global_fvm(model):
	build fixed global residual over all axial nodes
	initialize fixed inlet-repeated guess
	for iteration = 1..fixed_global_lm_steps:
		J = fixed finite-difference Jacobian(residual, state)
		step = solve((J^T J + lambda I) step = -J^T r)
		state = state + damping * step
	postprocess final state without convergence branch
```

Config knobs:

- `fixed_global_lm_steps`,
- `cinf_global_damping`,
- `cinf_global_regularization`,
- `cinf_finite_difference_step`.

Result metadata includes `cinf_solver="fixed_global_regularized_gauss_newton"`.

### 6.7 Workflow selection

Workflow code no longer treats `algorithm_mode` text as the solver algorithm.
`src/main/workflow.py` resolves the actual implementation:

```text
algorithm_mode = numerics.algorithm_mode
solver_type = _two_d_solver_type_for_algorithm_mode(numerics.two_d_solver_type, algorithm_mode)
guard_mode = _two_d_guard_mode_for_algorithm_mode(algorithm_mode)
run_full_2d_case(..., algorithm_mode=guard_mode, solver_type=solver_type)
```

Examples:

- `two_d_solver_type="method_of_lines"`, `algorithm_mode="cinf"` runs `cinf_method_of_lines`,
- `two_d_solver_type="method_of_lines"`, `algorithm_mode="normal"` runs `method_of_lines`,
- `two_d_solver_type="cinf_global_fvm"`, `algorithm_mode="normal"` normalizes back to `global_fvm`.

### 6.8 Important caveat

The C∞ solver package makes the solver control flow fixed-topology and smooth.
Full end-to-end differentiability also depends on the smoothness of chemistry,
transport, thermodynamic-property, and postprocessing functions called inside the
solver.  The C∞ package is the solver-algorithm layer; any hard branches inside
physical property models should be audited separately if derivatives through
those internals are required.

### 6.9 Fixed-topology rules used by `cinf_solvers`

Allowed in solver algorithms:

- fixed `for` loops over known mesh sizes,
- fixed RK4 microstep counts,
- fixed Newton / LM iteration counts,
- fixed finite-difference Jacobian perturbation patterns,
- fixed candidate banks such as `1..max_inner_substeps`,
- smooth weighted mixtures of candidate states.

Avoided in solver algorithms:

- adaptive `while` loops,
- convergence-dependent `break`,
- retry/fail branch selection,
- recursive bisection triggered by residual failure,
- adaptive SciPy IVP integration,
- SciPy root-solver success/failure branches,
- hard integer choices in the differentiable solver map.

---

## 7) 1D Stiff ODE Solver (Comparison Path)

### 7.1 Code path

- `src/models/reactor_1d/steady_methanation.py`

### 7.2 Numerical idea

Integrate stiff ODEs over axial coordinate with shared chemistry and transport:

- molar-flow source terms from stoichiometric kinetics,
- energy equation with wall heat exchange + reaction heat,
- pressure drop from Ergun model.

Solver backend is `solve_ivp` with stiff methods (`BDF`, `Radau`, etc.), plus configurable progress logging.

---

## 8) Assembly Helpers in `pde_assembly.py`

`src/models/reactor_2d/pde_assembly.py` provides explicit matrix/RHS constructors used by diagnostics and coupled transport step logic:

- `assemble_species_step_system(...)`
- `assemble_temperature_step_system(...)`
- `assemble_coupled_transport_step_system(...)`

Canonical per-step assembled form:

$$
A\,x=b
$$

with advection coefficients from `species_advection_coefficient(...)` and `heat_advection_coefficient(...)` defined in `src/models/reactor_2d/equations.py`.

---

## 9) Diagnostics and Numerical QA

Current implemented diagnostics:

- layer-wise numerical diagnostics rows,
- condition-related summaries,
- global nonlinear residual history,
- run metadata capture of numerics knobs.

Recommended future additions:

- explicit mass/energy conservation residual CSVs,
- systematic grid-convergence studies,
- region-wise stiffness indicators.

---

## 10) Practical Tuning Parameters

Important controls in scenario configs:

- mesh: `two_d_Nz`, `two_d_Nr`,
- mode: `two_d_solver_type`,
- C∞ fixed-topology controls: `two_d_fixed_rk_substeps_per_layer`, `two_d_fixed_newton_steps`, `two_d_fixed_global_lm_steps`, damping and regularization knobs,
- MOL integrator: method/`rtol`/`atol`/`max_step`,
- transport coefficients: axial/radial diffusion-conduction values,
- global nonlinear controls: method/tolerance/max-iterations/accept-near-residual,
- floor mode and floor values,
- per-mode logging cadence.

Taylor-signature studies use the 6D variable vector:

$$
(L_m, D_m, P_{in,bar}, T_{in,K}, T_{wall,K}, h_{wall,W/m^2/K})
$$

configured via `TaylorStudyConfig.steps`, `TaylorStudyConfig.evaluation_points`, and `TaylorStudyConfig.variable_names`.

---

## 11) Implementation Map (Quick Reference)

- `src/models/reactor_2d/solvers/method_of_lines.py`: normal adaptive MOL solver
- `src/models/reactor_2d/solvers/coupled_layer.py`: normal adaptive coupled-layer solver
- `src/models/reactor_2d/solvers/global_fvm.py`: normal adaptive global FVM solver
- `src/models/reactor_2d/cinf_solvers/smooth_primitives.py`: C∞ gates, floors, candidate weights, fixed-unroll helpers
- `src/models/reactor_2d/cinf_solvers/_shared.py`: C∞ solver state, operators, fixed Jacobian/Newton utilities
- `src/models/reactor_2d/cinf_solvers/method_of_lines.py`: fixed-RK4 C∞ MOL solver
- `src/models/reactor_2d/cinf_solvers/coupled_layer.py`: fixed-Newton C∞ coupled-layer solver with soft substep candidate mixing
- `src/models/reactor_2d/cinf_solvers/global_fvm.py`: fixed regularized Gauss-Newton C∞ global FVM solver
- `src/models/reactor_2d/pde_assembly.py`: explicit step matrix/RHS assembly helpers
- `src/models/reactor_2d/equations.py`: advection/source coefficient utilities
- `src/models/reactor_2d/diagnostics.py`: layer diagnostics records
- `src/models/reactor_1d/steady_methanation.py`: 1D stiff solve
- `src/main/workflow.py`: orchestration, output gating, fallback behavior

This is the authoritative method-to-code map for current implementation.
