"""
Literature CO2 methanation rate-model helpers for benchmark comparison.
Zhang 2020 equations use partial pressures in MPa as printed in the paper.
Convert rates before coupling to PDE source terms.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import exp, sqrt

R = 8.314462618  # J/mol/K

def _safe(x: float, eps: float = 1e-300) -> float:
    return x if abs(x) > eps else eps

def zhang_model_a(T_K: float, P_H2: float, P_CO2: float, P_CH4: float = 0.0, P_H2O: float = 0.0, *, apply_author_factor: bool = True) -> float:
    """Zhang 2020 Model A, mol/(g_cat*s), P_i in MPa. Author comparison used factor 1/8."""
    k1 = 3.46e-4 * exp((77500.0/R) * (1.0/555.0 - 1.0/T_K))
    KOH = 0.5 * exp((22400.0/R) * (1.0/555.0 - 1.0/T_K))
    KH2 = 0.44 * exp((-6200.0/R) * (1.0/555.0 - 1.0/T_K))
    Kmix = 0.88 * exp((-10000.0/R) * (1.0/555.0 - 1.0/T_K))
    Keq = exp(4400.0/T_K - 4.036)
    denom = 1.0 + KOH*(P_H2O/sqrt(_safe(P_H2))) + KH2*sqrt(_safe(P_H2)) + Kmix*sqrt(_safe(P_CO2))
    driving = 1.0 - (P_CH4 * P_H2O**2)/_safe((P_H2**4)*P_CO2*Keq)
    rate = k1*sqrt(_safe(P_H2))*sqrt(_safe(P_CO2))/denom * driving
    return rate/8.0 if apply_author_factor else rate

def zhang_model_b(T_K: float, P_H2: float, P_CO2: float, P_CH4: float = 0.0, P_H2O: float = 0.0) -> float:
    """Zhang 2020 Model B, mol/(g_cat*s), P_i in MPa."""
    k = 6.41e-5 * exp((93600.0/R) * (1.0/555.0 - 1.0/T_K))
    KOH = 0.62 * exp((64300.0/R) * (1.0/555.0 - 1.0/T_K))
    Keq = 137.0 * (T_K ** -3.998) * exp(158700.0/(R*T_K))
    denom = 1.0 + KOH*(P_H2O/sqrt(_safe(P_H2)))
    driving = 1.0 - (P_CH4 * P_H2O**2)/_safe((P_H2**4)*P_CO2*Keq)
    return k*(P_H2**0.31)*(P_CO2**0.16)/denom * driving

def zhang_model_c(T_K: float, P_CO2: float, *, apply_author_factor: bool = True) -> float:
    """Zhang 2020 Model C, mol/(g_cat*h), P_CO2 in MPa. Author comparison used factor 1/40."""
    k = 1.36e2 * exp(-2.28e4/(R*T_K))
    rate = k*P_CO2/(1.0 + 270.0*P_CO2)
    return rate/40.0 if apply_author_factor else rate

@dataclass(frozen=True)
class Zhang2020Conditions:
    catalyst_bed_length_m: float = 1.5
    reactor_length_m: float = 2.0
    reactor_tube_inner_diameter_m: float = 0.028
    reactor_tube_wall_thickness_m: float = 0.003
    radial_model_domain_m: float = 0.03
    catalyst_particle_diameter_m: float = 0.0034
    porosity: float = 0.481
    inlet_pressure_MPa_abs: float = 0.6
    inlet_temperature_K: float = 473.0
    coolant_temperature_K: float = 473.0
    GHSV_h_inv: float = 3248.0
    y_H2: float = 0.76
    y_CO2: float = 0.19
    y_N2: float = 0.05
    h_wall_to_coolant_W_m2_K: float = 700.0

def zhang2020_partial_pressures_MPa(cond: Zhang2020Conditions = Zhang2020Conditions()) -> dict[str, float]:
    return {
        'H2': cond.inlet_pressure_MPa_abs * cond.y_H2,
        'CO2': cond.inlet_pressure_MPa_abs * cond.y_CO2,
        'N2': cond.inlet_pressure_MPa_abs * cond.y_N2,
    }

def mol_per_gcat_s_to_mol_m3bed_s(rate: float, rho_cat_kg_m3: float = 2081.0, epsilon: float = 0.481) -> float:
    return rate * 1000.0 * rho_cat_kg_m3 * (1.0 - epsilon)

def mol_per_gcat_h_to_mol_m3bed_s(rate: float, rho_cat_kg_m3: float = 2081.0, epsilon: float = 0.481) -> float:
    return (rate/3600.0) * 1000.0 * rho_cat_kg_m3 * (1.0 - epsilon)
