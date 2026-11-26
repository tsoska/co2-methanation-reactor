# Physical model and numerical formulation

The literature supporting the physical closures and benchmark inputs is listed in [References](references.md).

## Scope and state variables

The main transient workflows are `src/workflows/pseudohomogeneous_1d.py` and `src/workflows/pseudohomogeneous_2d.py`. They resolve CO₂, H₂, CH₄, H₂O and N₂ concentrations (per gas volume) and one common gas/solid temperature. The axial model has one cross-section-averaged state at each axial cell; the axisymmetric model has a state at each cylindrical finite volume. Earlier steady and heterogeneous solvers remain in the codebase for reproducibility and are not the primary research interface.

## Species and energy

For bed porosity $\varepsilon_b$, stoichiometric coefficient $\nu_i$ and effective reaction rate per catalyst-pellet volume $r_{\rm eff}=\eta r_{\rm intrinsic}$, the species balance is

$$\varepsilon_b\frac{\partial C_i}{\partial t}=-\nabla\cdot\mathbf N_i+(1-\varepsilon_b)\nu_i r_{\rm eff}.$$

Here $\mathbf N_i$ contains superficial-velocity advection and bed dispersion; the diffusive contribution includes the bed porosity. The divergence is axial in 1D and cylindrical axisymmetric in 2D. For the common-temperature energy equation the stored energy per bed volume is expressed as

$$\mathcal U=\varepsilon_b\sum_i C_i[h_i(T)-RT]+(1-\varepsilon_b)\rho_{\rm cat}\int^T c_{p,\rm cat}(\theta)\,d\theta.$$

The internal-energy balance uses species enthalpy fluxes, conductive/dispersive heat fluxes and wall cooling. Formation enthalpies are included, so an additional explicit reaction-heat source would double count the reaction energy. The 1D wall source is $4U(T_c-T)/D$. The 2D wall uses a Robin flux with the near-wall cell conduction resistance and wall-to-coolant coefficient; the 1D overall coefficient and 2D wall coefficient are not interchangeable.

## Kinetics and pellet effectiveness

`src/chemistry/koschany.py` implements the reversible [Koschany LHHW expression](references.md#koschany-2016) in bar, with parameters attributed to [Zimmermann et al. (2020)](references.md#zimmermann-2020), Appendix A.3, Table A.4. The mass-specific rate is converted to pellet-volume units by the configured catalyst density. `src/models/reactor_2d/solvers/transient/_pellet_integral.py` evaluates an approximate generalized Thiele modulus. For equal species diffusivity within an isothermal pellet and a single stoichiometric path, set $s=\operatorname{sign}(r_s)$ and $C_i(x)=C_{i,s}+s\nu_i x$. Let $x_*$ denote the first equilibrium point or reactant exhaustion. Then

$$I=\int_0^{x_*}|r(C(x),T)|\,dx,\qquad \phi_R=\frac{R_p|r_s|}{\sqrt{2D_{\rm eff}I}},$$

$$\eta=\frac{3}{\phi_R^2}(\phi_R\coth\phi_R-1).$$

The spherical first-order formula ([Thiele, 1939](references.md#thiele-1939)) is exact for first-order kinetics; its use with nonlinear reversible kinetics is an approximation. The code uses a scalar bracket and quadrature, not a nonlinear pellet field solver. External film resistance is neglected. The common effective diffusivity is scaled by the local gas diffusivity ratio, rather than solving multicomponent pore diffusion.

## Flow and boundary conditions

The gas pressure is linked to concentrations by $p=RT\sum_i C_i$. The 1D workflow uses quasi-steady axial [Ergun flow](references.md#ergun-1952). In 2D, a local isotropic Darcy–Forchheimer/Ergun relation drives axial and radial superficial velocity:

$$-\nabla p=(a+b\rho|\mathbf u|)\mathbf u,$$

with $a=150(1-\varepsilon_b)^2\mu/(\varepsilon_b^3d_p^2)$ and $b=1.75(1-\varepsilon_b)/(\varepsilon_b^3d_p)$. There is no inertial momentum equation. The feed is prescribed as molar flux; the outlet reservoir pressure is fixed explicitly or inferred initially from the isothermal Ergun estimate when the configuration specifies `null`. Under fixed-flow operation `feed.pressure_bar` is nominal, not an independently imposed inlet pressure for every time. The axial inlet species and enthalpy fluxes are imposed; no additional diffusive or conductive inlet flux is added. The outlet has zero diffusive/conductive axial flux. The axis and outer wall are impermeable; radial heat transfer occurs through the cooled wall.

## Transport closures

`src/chemistry/local_transport.py` evaluates local viscosity, gas conductivity, density and a gas diffusivity proxy from concentration and temperature. The proxy is $D_g=1.2\mu/\rho$ (constant Schmidt number $1/1.2$), not a binary multicomponent diffusion calculation. In 1D `axial_dispersion_model` selects the scaled coefficient or [Edwards–Richardson expression](references.md#edwards-richardson-1968). The default 1D axial energy implementation uses a [Specchia-type](references.md#specchia-1980) stagnant-bed plus flow-dependent contribution (`_enthalpy_rhs.py::axial_conductivities`). The 2D implementation scales configured axial and radial coefficients by local gas-property ratios (`pressure_flow_2d.py::LocalTransportMixin`). The 1D configuration can select `axial_thermal_conductivity_model: "scaled"` for the same axial conductivity law as 2D, and can provide a `transport` object containing the two axial reference coefficients. A zero configured axial thermal conductivity disables that transport term. The matched dimensional-limit test uses nonzero identical axial reference coefficients and the scaled closures in both models. The comparison script explicitly selects these closures and records the axial coefficients; the current comparison manifest sets both axial coefficients to zero, while local gas properties remain variable. Existing results generated before this configuration change require reassessment before use as matched comparisons.

## Numerics

Cell-centred finite volumes, upwind convective fluxes, neighbouring-cell gradients for diffusive/thermal fluxes and exact annular areas are used. The resulting stiff method-of-lines system is integrated with SciPy BDF in 1D and BDF or Radau in 2D. The 2D integration coordinates replace the H₂ concentration coordinate by pressure relative to the outlet, with H₂ reconstructed from the EOS. This is a change of variables, not a pressure projection. Solver tolerances and step limits are configurable. Concentration and temperature are checked for nonphysical values after integration. The code includes spatial balance diagnostics; these are not substitutes for independent validation.

The separate `scripts/compare_thermal_1d.py` solves gas and solid energy balances with an interphase term $H_{gs}(T_s-T_g)$. Its intrinsic kinetics are evaluated at the solid temperature with the local gas partial pressures, axial stagnant conduction acts on the solid, flow-induced thermal dispersion acts on the gas, and wall cooling acts on the solid. The [Wakao-reference](references.md#wakao-1979) configuration uses a constant volumetric $H_{gs}$. This experimental script is not a full heterogeneous reactor/pellet model.

## Interpreting output

`CO2_boundary_deficit` is $1-\dot n_{\rm CO2,out}/\dot n_{\rm CO2,in}$. During start-up it includes accumulation; it only coincides with reaction consumption divided by feed at stationary inventory. Outlet-cell temperature is not the exact boundary temperature and its sampling position changes with the mesh. Coarse-grid results and short transients do not establish a converged steady state.
