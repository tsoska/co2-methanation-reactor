"""Koschany LHHW: Zimmermann 2020 Appendix A.3, Table A.4.
Pressures: bar; intrinsic rate: mol/(g catalyst s). No fitted activity scaling.
Density must be kg catalyst per m3 pellet (not bed or skeletal density).
"""
import numpy as np
from . import RGAS

# Koschany et al. (2016), doi:10.1016/j.apcatb.2015.07.026;
# parameter source: Zimmermann et al. (2020), doi:10.1016/j.cej.2019.123704, Appendix A.3.
DEFAULTS = dict(model="koschany_lhhw", catalyst_density_kg_m3=1244.0,
    reversible=True, reference_temperature_K=555.0,
    k_ref_mol_gcat_s_bar=3.46e-4, activation_energy_J_mol=77500.0,
    K_OH_ref_bar_mhalf=0.5, K_H2_ref_bar_mhalf=0.44,
    K_mix_ref_bar_mhalf=0.88, adsorption_OH_J_mol=22400.0,
    adsorption_H2_J_mol=-6200.0, adsorption_mix_J_mol=-10000.0)

def validate(config):
    unknown=set(config)-set(DEFAULTS)
    if unknown: raise ValueError(f"Unknown Koschany parameters: {unknown}")
    out={**DEFAULTS, **config}
    if out['model'] != 'koschany_lhhw': raise ValueError('Unknown kinetic model')
    if type(out['reversible']) is not bool: raise ValueError('reversible must be boolean')
    for key,value in out.items():
        if key in ('model','reversible'): continue
        if not np.isfinite(value): raise ValueError(f'Nonfinite {key}')
        if not key.startswith('adsorption_') and value <= 0: raise ValueError(f'Nonpositive {key}')
    return out

class KoschanyRate:
    def __init__(self, config):
        self.config=validate(config)

    @staticmethod
    def equilibrium_bar(T):
        return 137.0*np.asarray(T)**(-3.998)*np.exp(158700.0/(RGAS*np.asarray(T)))

    def mass_rate(self, pressure_bar, T):
        p=np.maximum(np.asarray(pressure_bar, float),0.0)
        T=np.asarray(T,float)
        if np.any(T<=0): raise ValueError('Temperature must be positive')
        cfg=self.config
        d=(1/cfg['reference_temperature_K']-1/T)/RGAS
        k=cfg['k_ref_mol_gcat_s_bar']*np.exp(cfg['activation_energy_J_mol']*d)
        oh=cfg['K_OH_ref_bar_mhalf']*np.exp(cfg['adsorption_OH_J_mol']*d)
        h=cfg['K_H2_ref_bar_mhalf']*np.exp(cfg['adsorption_H2_J_mol']*d)
        mix=cfg['K_mix_ref_bar_mhalf']*np.exp(cfg['adsorption_mix_J_mol']*d)
        # Floors only regularize the singular empirical law at reactant exhaustion.
        co2=np.maximum(p[0],1e-12); h2=np.maximum(p[1],1e-12)
        q=p[2]*p[3]**2/(co2*h2**4*self.equilibrium_bar(T)) if cfg['reversible'] else 0.0
        den=1+oh*p[3]/np.sqrt(h2)+h*np.sqrt(h2)+mix*np.sqrt(co2)
        return k*np.sqrt(co2*h2)*(1-q)/den**2

    def __call__(self, concentration, T):
        return self.mass_rate(np.maximum(concentration,0)*RGAS*T/1e5,T)*1000*self.config['catalyst_density_kg_m3']
