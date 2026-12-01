# Consolidated Equations and Physical Model

This file consolidates the physical model equations used by the reactor code and clarifies which equations are solved as radial fields versus bulk axial updates.

---

## 1) Model Mapping and Symbolic Form

For design/operating input

$$
x=(L,D,P_{in},T_{in},T_{wall},h_{wall})
$$

the workflow produces multi-output reactor responses $y$.

Representative map:

$$
F:\Omega\subset\mathbb{R}^2\to\mathbb{R}^m,
\quad x\mapsto y
$$

with outputs including conversion, selectivity, pressure, and temperature-based summaries.

Current Taylor-study variable units are:

- $L$ in m,
- $D$ in m,
- $P_{in}$ in bar,
- $T_{in}$ in K,
- $T_{wall}$ in K,
- $h_{wall}$ in W/m$^2$/K.

For derivative-signature analysis the project uses jets up to order $K$:

$$
J^K_{x_0}F=\{D^\alpha F(x_0): |\alpha|\le K\}
$$

and Taylor reconstruction around anchors:

$$
T_KF(x;x_0)=\sum_{|\alpha|\le K}\frac{D^\alpha F(x_0)}{\alpha!}(x-x_0)^\alpha
$$

---

## 2) Chemistry Core

Reaction basis:

$$
\mathrm{CO_2 + 4H_2 \rightleftharpoons CH_4 + 2H_2O}
$$

Species vector (default ordering):

$$
\mathbf{\nu}=(-1,-4,+1,+2,0)
$$

for `CO2, H2, CH4, H2O, N2`.

Local source terms are evaluated cell-by-cell from local pressure, temperature, and composition through `MethanationKinetics`.

---

## 3) 2D Axisymmetric Steady Formulation (Axial March)

The implemented 2D model is steady with axial coordinate $z$ as the marching direction and radial coordinate $r$ discretized by finite-volume operators.

### 3.1 Species structure

For each species at an axial step:

$$
\frac{u}{\Delta z}C^{n+1}-\mathcal{L}_r(C^{n+1})
=
\frac{u}{\Delta z}C^n + S_{\mathrm{rxn}}(C^n,T^n)
$$

where:

- $u$ is superficial velocity,
- $\mathcal{L}_r$ is radial diffusion operator,
- $S_{\mathrm{rxn}}$ is stoichiometric reaction source.

### 3.2 Energy structure

$$
\frac{\rho c_p u}{\Delta z}T^{n+1}-\mathcal{L}_{r,T}(T^{n+1})
=
\frac{\rho c_p u}{\Delta z}T^n + S_{\mathrm{wall}} + S_{\mathrm{rxn,heat}}
$$

where radial conduction and wall exchange are handled by thermal operator + source, and reaction heat is added from local kinetics and enthalpy.

### 3.3 Pressure and total flow

Pressure and total molar flow are bulk-updated axially, not solved as radial PDE fields:

- pressure: Ergun relation,
- total flow: area-averaged stoichiometric source contribution.

So the 2D model is hybrid: radial transport fields + bulk axial updates.

---

## 4) 1D Steady Plug-Flow Formulation

State (conceptually):

$$
\mathbf{y}=[T,P,F_{CO_2},F_{H_2},F_{CH_4},F_{H_2O},F_{N_2}]
$$

Integrated with stiff ODE methods (`solve_ivp`) using the same chemistry and packed-bed transport building blocks.

The 1D equations include:

- species molar flow evolution from stoichiometric source,
- energy equation with reaction heat and wall exchange,
- pressure drop from Ergun relation.

---

## 5) Thermochemistry and Transport Blocks

Thermochemistry provides:

- species and mixture heat capacities,
- enthalpy/entropy/equilibrium terms,
- temperature-dependent properties used in source and transport updates.

Transport provides:

- viscosity/conductivity/diffusivity estimates,
- packed-bed wall/bed heat transfer correlations,
- pressure-drop model.

---

## 6) Smoothing / Positivity Concepts

The solver supports floor handling modes (e.g., `cinf`, `hard`) to keep state physically admissible in numerically stiff regions.

A smooth maximum surrogate is used in derivative-signature contexts:

$$
T_{\max,\tau}=\sum_i s_iT_i,
\quad
s_i=\frac{\exp(T_i/\tau-\overline{T/\tau})}{\sum_j\exp(T_j/\tau-\overline{T/\tau})}
$$

This remains $C^\infty$ for fixed $\tau>0$.

---

## 7) Numerical-Physics Boundary

Physics-model responsibilities:

- defining source terms and constitutive relations.

Numerical responsibilities:

- building radial operators,
- constructing discrete systems,
- marching/solving nonlinear systems,
- managing floors and diagnostics.

That separation is implemented explicitly through the `reactor_2d` assembly/marcher split and reusable numerics modules.
