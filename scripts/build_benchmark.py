"""Build *screening* configurations of the Bremer (2020) 2-D reference.

This does NOT reproduce the paper's state-dependent closures. It derives
physically motivated limits, labels them as such, and never fits to outputs.
Run: python scripts/build_benchmark.py  (from package root)
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path

R_GAS = 8.31446261815324
ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs'

# Bremer (2020), Advanced Operating Strategies for Non-Isothermal Fixed-Bed
# Reactors Exemplified for CO2 Methanation, Table 3.2 and Appendix A.4.
radius_m = 0.010
length_m = 2.5
wall_thickness_m = 0.002
wall_lambda_W_m_K = 20.0
porosity_bed = 0.4
particle_diameter_m = 0.002
p_in_Pa = 5.0e5
T_in_K = 300.0
T_cool_K = 550.0
u_in_m_s = 1.0
alpha_cool_W_m2_K = 500.0
pore_diameter_m = 10e-9
porosity_pellet = 0.6
tortuosity_pellet = 2.0
T_diffusivity_reference_K = 550.0

# Required as a gas cp proxy for the convective part of radial thermal conductivity.
# 2946 J/(kg K) is stated in Bremer Tab. A.1 (NOT in Tab. 3.2).
cp_gas_proxy_J_kg_K = 2946.0

M = {'CO2':0.0440095,'H2':0.00201588, 'CH4':0.016043, 'H2O':0.01801528, 'N2':0.0280134}
x = {'CO2':0.2, 'H2':0.8, 'CH4':0., 'H2O':0., 'N2':0.}
M_mixture = sum(x[s]*M[s] for s in x)
rho_in_kg_m3 = p_in_Pa*M_mixture/(R_GAS*T_in_K)
flow_mol_s = p_in_Pa*math.pi*radius_m**2*u_in_m_s/(R_GAS*T_in_K)

# Eq. (3.36), cylindrical jacket resistance: alpha_wall -> infinity is the
# BEST possible heat transfer from bed boundary to coolant. No arbitrary alpha_wall.
R_inner_film = 0.0
R_metal = radius_m*math.log((radius_m+wall_thickness_m)/radius_m)/wall_lambda_W_m_K
R_outer_film = radius_m/(alpha_cool_W_m2_K*(radius_m+wall_thickness_m))
h_wall_upper_limit = 1.0/(R_inner_film+R_metal+R_outer_film)

# Eq. (A.18) convection only, leaving unknown nonnegative lambda_cond,r out.
# This is a LOWER bound at the inlet/proxy-property state, not an actual constant
# valid throughout the reacting bed.
lambda_r_conv_only = (
    1.15*rho_in_kg_m3*u_in_m_s*cp_gas_proxy_J_kg_K*particle_diameter_m
    /(8.0*(2.0-(1.0-particle_diameter_m/radius_m)**2))
)
# Eq. (A.17) D_r = (1-sqrt(1-eps))D_m + u*dp/8.
# This uses the convective term only (lower bound at this flow).
D_radial_conv_only = u_in_m_s * particle_diameter_m / 8.0

# Eq. (3.39), Eq. (3.40): neglecting positive molecular resistance provides
# an upper bound for pellet Deff. Evaluate at T=550 K for a single constant proxy.
D_knudsen_CO2 = pore_diameter_m/3.0*math.sqrt(8.0*R_GAS*T_diffusivity_reference_K/(math.pi*M['CO2']))
D_pellet_upper_limit = (porosity_pellet/tortuosity_pellet**2)*D_knudsen_CO2

# Literal config shape follows the previously executed PseudoHomogeneous2D workflow.
base = {
  'reactor': {
    'Nz':64,'Nr':8,'radial_stretch_power':1.0,
    'length_m':length_m,'diameter_m':2.0*radius_m,
    'bed_porosity':porosity_bed,'particle_diameter_m':particle_diameter_m},
  'feed': {
    'pressure_bar':p_in_Pa/1e5,'temperature_K':T_in_K,
    'total_molar_flow_mol_s':flow_mol_s,'mole_fractions':x},
  'cooling':{
    'temperature_K':T_cool_K,
    'wall_heat_transfer_W_m2_K':h_wall_upper_limit},
  'pellet':{
    'shells':6,'film_mass_transfer':False,
    'effective_diffusivity_m2_s':D_pellet_upper_limit,
    'gas_solid_mass_transfer_m_s':0.002},
  'thermal':{
    'initial_solid_temperature_K':T_in_K,
    'gas_solid_heat_transfer_W_m3_K':100000.0},
  'kinetics':{
    'model':'koschany_lhhw','catalyst_density_kg_m3':2355.2,
    'reversible':True,'reference_temperature_K':555.0,
    'k_ref_mol_gcat_s_bar':0.000346,
    'activation_energy_J_mol':77500.0,
    'K_OH_ref_bar_mhalf':0.50,'K_H2_ref_bar_mhalf':0.44,
    'K_mix_ref_bar_mhalf':0.88,
    'adsorption_OH_J_mol':22400.0,
    'adsorption_H2_J_mol':-6200.0,
    'adsorption_mix_J_mol':-10000.0},
  'boundary':{'inlet_flow_mode':'fixed_molar_flow','outlet_pressure_bar':None},
  'time':{
    't_end_s':100.0,'outputs':51,'rtol':1e-7,'atol':1e-9,
    'max_step_s':1.0,'method':'Radau','pressure_atol_Pa':1e-4},
  'output':{
    'directory':'results/bremer2020_screen_64x8_100s','basename':'reactor_2d'},
  'model':'pseudohomogeneous_2d_integral_thiele',
  'transport':{
    'axial_species_diffusivity_m2_s':0.0,
    'radial_species_diffusivity_m2_s':D_radial_conv_only,
    'axial_thermal_conductivity_W_m_K':0.0,
    'radial_thermal_conductivity_W_m_K':lambda_r_conv_only}
}
CONFIGS.mkdir(exist_ok=True,parents=True)

def write(name,data):
    (CONFIGS/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

write('bremer2020_screen_64x8_100s.json',base)
smoke=copy.deepcopy(base)
smoke['reactor'].update(Nz=12,Nr=4)
smoke['time'].update(t_end_s=1.0,outputs=6,max_step_s=0.1)
smoke['output']['directory']='results/bremer2020_smoke_12x4_1s'
write('bremer2020_smoke_12x4_1s.json',smoke)
reference_resolution=copy.deepcopy(base)
reference_resolution['reactor'].update(Nz=416,Nr=8)
reference_resolution['time'].update(t_end_s=150.0,outputs=51)
reference_resolution['output']['directory']='results/bremer2020_resolution_416x8_150s'
write('bremer2020_resolution_416x8_150s.json',reference_resolution)

meta={
  'reference':'Bremer (2020), dissertation, Table 3.2, Appendix A.4, Eqs. (3.36),(3.39),(3.40),(A.18),(A.17)',
  'purpose':'transport-limit SCREEN ONLY, NOT quantitative validation',
  'F_in_mol_s_ideal_gas':flow_mol_s,
  'rho_in_kg_m3':rho_in_kg_m3,
  'M_feed_kg_mol':M_mixture,
  'coolant_side_heat_transfer_W_m2K_published':alpha_cool_W_m2_K,
  'gas_to_coolant_inner_basis_h_upper_bound_W_m2K':h_wall_upper_limit,
  'lambda_r_convective_contribution_only_at_inlet_W_mK':lambda_r_conv_only,
  'radial_D_convective_contribution_only_at_inlet_m2_s':D_radial_conv_only,
  'pellet_Deff_upper_limit_at_550K_m2_s':D_pellet_upper_limit,
  'published_expected_total_coolant_duty_kW':1.7,
  'unresolved':[
    'published gas-to-wall heat transfer resistance alpha_w, state-dependent',
    'static/radiative bed contribution lambda_cond,r and dynamic gas properties',
    'molecular contribution to pellet diffusion and true temperature dependence',
    'full matching of Bremer Thiele/equilibrium reference closure',
    'published solid heat capacity 1107 J/kg/K; current installed 2D defaults 500 J/kg/K',
    'Eisfeld-Schnitzlein pressure versus current local Ergun/Darcy-Forchheimer',
    'axial upwind numerical dispersion matching requires approximately 416-500 cells'
  ]
}
(ROOT/'configs/derived_parameters.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
print(json.dumps(meta,ensure_ascii=False,indent=2))
