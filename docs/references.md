# References

The following bibliography identifies the literature used for the transient reactor models, their constitutive relations and the benchmark configurations. A reference to a correlation does not imply validation of its applicability to every operating condition.

## Reaction kinetics and pellet effectiveness

<a id="koschany-2016"></a>
**[1]** Koschany, F., Schlereth, D., & Hinrichsen, O. (2016). On the kinetics of the methanation of carbon dioxide on coprecipitated NiAl(O)x. *Applied Catalysis B: Environmental*, **181**, 504–516. [DOI: 10.1016/j.apcatb.2015.07.026](https://doi.org/10.1016/j.apcatb.2015.07.026).

<a id="zimmermann-2020"></a>
**[2]** Zimmermann, R. T., Bremer, J., & Sundmacher, K. (2020). Optimal catalyst particle design for flexible fixed-bed CO₂ methanation reactors. *Chemical Engineering Journal*, **387**, 123704. [DOI: 10.1016/j.cej.2019.123704](https://doi.org/10.1016/j.cej.2019.123704).

<a id="thiele-1939"></a>
**[3]** Thiele, E. W. (1939). Relation between catalytic activity and size of particle. *Industrial & Engineering Chemistry*, **31**(7), 916–920. [DOI: 10.1021/ie50355a027](https://doi.org/10.1021/ie50355a027).

## Packed-bed transport and heat transfer

<a id="ergun-1952"></a>
**[4]** Ergun, S. (1952). Fluid flow through packed columns. *Chemical Engineering Progress*, **48**(2), 89–94. [Bibliographic record](https://belinrae.inrae.fr/index.php?id=215021&lvl=notice_display).

<a id="specchia-1980"></a>
**[5]** Specchia, V., Baldi, G., & Sicardi, S. (1980). Heat transfer in packed bed reactors with one phase flow. *Chemical Engineering Communications*, **4**(1–3), 361–380. [DOI: 10.1080/00986448008935916](https://doi.org/10.1080/00986448008935916).

<a id="edwards-richardson-1968"></a>
**[6]** Edwards, M. F., & Richardson, J. F. (1968). Gas dispersion in packed beds. *Chemical Engineering Science*, **23**(2), 109–123. [DOI: 10.1016/0009-2509(68)87056-3](https://doi.org/10.1016/0009-2509%2868%2987056-3).

<a id="wakao-1979"></a>
**[7]** Wakao, N., Kaguei, S., & Funazkri, T. (1979). Effect of fluid dispersion coefficients on particle-to-fluid heat transfer coefficients in packed beds: correlation of Nusselt numbers. *Chemical Engineering Science*, **34**(3), 325–336. [DOI: 10.1016/0009-2509(79)85064-2](https://doi.org/10.1016/0009-2509%2879%2985064-2).

<a id="dixon-1996"></a>
**[8]** Dixon, A. G. (1996). An improved equation for the overall heat transfer coefficient in packed beds. *Chemical Engineering and Processing: Process Intensification*, **35**(5), 323–331. [DOI: 10.1016/0255-2701(96)80012-2](https://doi.org/10.1016/0255-2701%2896%2980012-2).

## Thermochemistry

<a id="mcbride-1993"></a>
**[9]** McBride, B. J., Gordon, S., & Reno, M. A. (1993). *Coefficients for Calculating Thermodynamic and Transport Properties of Individual Species*. NASA Technical Memorandum 4513. [NASA Technical Reports Server](https://ntrs.nasa.gov/citations/19940013151). Reference for the NASA polynomial representation; the exact provenance of every coefficient in the species catalogue has not been established.

## Reactor modelling and benchmark literature

<a id="kiewidt-2015"></a>
**[10]** Kiewidt, L., & Thöming, J. (2015). Predicting optimal temperature profiles in single-stage fixed-bed reactors for CO₂-methanation. *Chemical Engineering Science*, **132**, 59–71. [DOI: 10.1016/j.ces.2015.03.068](https://doi.org/10.1016/j.ces.2015.03.068).

<a id="bremer-2020"></a>
**[11]** Bremer, J. (2020). *Advanced Operating Strategies for Non-Isothermal Fixed-Bed Reactors Exemplified for CO₂ Methanation*. Doctoral dissertation, Otto von Guericke University Magdeburg. [Institutional repository](https://pure.mpg.de/pubman/item/item_3266428_5/component/file_3337049/Bremer_Jens_Dissertation_2020.pdf).

<a id="zhang-2020"></a>
**[12]** Zhang, W., Machida, H., Takano, H., Izumiya, K., & Norinaga, K. (2020). Computational fluid dynamics simulation of CO₂ methanation in a shell-and-tube reactor with multi-region conjugate heat transfer. *Chemical Engineering Science*, **211**, 115276. [DOI: 10.1016/j.ces.2019.115276](https://doi.org/10.1016/j.ces.2019.115276).

## Correspondence to the implementation

| Model component | Literature | Implementation and scope |
|---|---|---|
| Intrinsic methanation rate | [1](#koschany-2016), [2](#zimmermann-2020) | [`koschany.py`](../src/chemistry/koschany.py): reversible LHHW law in bar; the parameter set is attributed in the implementation to [2], Appendix A.3, Table A.4 (Eqs. A.25–A.28). Mass-specific rates are converted using the configured catalyst density. The original table has not been independently re-audited parameter by parameter. |
| Pellet effectiveness | [3](#thiele-1939) | [`_pellet_integral.py`](../src/models/reactor_2d/solvers/transient/_pellet_integral.py) and [`_pellet.py`](../src/models/reactor_2d/solvers/transient/_pellet.py): spherical first-order effectiveness relation with an integral generalized modulus. The nonlinear reversible extension is an approximation, not an exact pellet solution or a reproduction of [2]. |
| Pressure loss | [4](#ergun-1952) | [`_flow.py`](../src/models/reactor_2d/solvers/transient/_flow.py), [`pressure_flow_2d.py`](../src/workflows/pressure_flow_2d.py), [`packed_bed.py`](../src/physics/transport/packed_bed.py): quasi-steady Ergun resistance with coefficients 150 and 1.75; the multidimensional implementation uses a local porous-medium extension. |
| Axial thermal conductivity | [5](#specchia-1980) | [`_enthalpy_rhs.py`](../src/models/reactor_2d/solvers/transient/_enthalpy_rhs.py), `axial_conductivities`: stagnant and flow-induced terms in the 1D Specchia-type closure. The alternative scaled closure and the default 2D coefficients are not evaluations of this correlation. |
| Axial species dispersion | [6](#edwards-richardson-1968) | [`pseudohomogeneous_1d.py`](../src/workflows/pseudohomogeneous_1d.py), `_axial_dispersion_faces`: optional Edwards–Richardson-type expression, written with interstitial speed, a common diffusivity proxy and a separate voidage factor in the species flux. |
| Gas–solid heat exchange | [7](#wakao-1979) | [`compare_thermal_1d.py`](../scripts/compare_thermal_1d.py), [`reference_430K_wakao.json`](../configs/reference_430K_wakao.json): the Wakao correlation is the reference for the configured constant volumetric heat-transfer coefficient. The script does not recalculate the Nusselt number locally. |
| Overall heat transfer | [8](#dixon-1996) | [`compare_profiles.py`](../src/workflows/compare_profiles.py), `dixon_u`: a helper evaluating the overall coefficient from radial conductivity, wall coefficient and tube diameter. The transient solvers read their cooling coefficients from the configuration; the helper is not automatically invoked to calculate those inputs. |
| Ideal-gas thermochemistry | [9](#mcbride-1993) | [`thermo_nasa.py`](../src/chemistry/thermo_nasa.py), [`species_catalog.py`](../src/chemistry/species_catalog.py): NASA seven-coefficient form for heat capacity, enthalpy and entropy. |
| Reactor design context | [10](#kiewidt-2015) | Literature background for temperature profiles and heat management; reference configurations are adapted research cases, not verified reproductions. |
| Literature-inspired screening | [11](#bremer-2020) | [`build_benchmark.py`](../scripts/build_benchmark.py), [`derived_parameters.json`](../configs/derived_parameters.json): screening inputs attributed to Table 3.2 and Appendix A.4. Full matching of transport, pellet and boundary closures has not been demonstrated. |
| Optional experimental/CFD benchmark | [12](#zhang-2020) | [`zhang2020_detailed_validation.py`](../src/validation/zhang2020_detailed_validation.py), [`kinetics_methanation.py`](../src/chemistry/kinetics_methanation.py): separate historical validation pathways. External extracted and digitized data are retained in this working copy; the current primary transient models do not use these legacy rate variants. |

## Correlation conventions and limitations

- The Specchia-type conductivity is expressed as a sum of stagnant-bed conduction and a flow contribution, the latter proportional to the local gas volumetric heat capacity and superficial speed. The original paper metadata and the same algebraic form in subsequent literature have been identified; the correlation range and extrapolation to all simulated conditions have not been established.
- The dispersion implementation evaluates `D_ax = 0.73 D_g + 0.5 (|u| d_p / eps)^2 / (|u| d_p / eps + 9.7 D_g)`, with superficial velocity `u`. The species flux separately includes `eps`. The common gas diffusivity `D_g = 1.2 mu/rho` is a constant-Schmidt-number approximation, not a species-specific molecular diffusivity. The local gas viscosity and conductivity use simplified dilute-gas estimates and arithmetic/harmonic mixture averaging, not the full Wilke mixture law.
- The reference Wakao relation is `Nu_p = 2 + 1.1 Re_p^0.6 Pr^(1/3)`, with `h_gs = Nu_p k_g / d_p`; for spherical particles the volumetric coefficient is `H_gs = 6 (1-eps) h_gs / d_p`. The configured value is 1,566,106.4 W/(m³ K); its reference-state calculation is not reproduced by the comparison script.
- The Dixon helper evaluates `1/U = 1/h_w + D/(6 lambda_r) (Bi+3)/(Bi+4)`, with `Bi = h_w D/(2 lambda_r)`. The independent coolant and wall coefficients specified in the transient input files are not attributed to this helper unless their derivation is documented.
- The historical steady-state transport functions, simplified gas-property constants and numerical reference coefficients require further provenance checks. Bibliographic records identify the relevant publications; they do not establish a parameter-by-parameter audit or experimental validation of all retained model variants.
