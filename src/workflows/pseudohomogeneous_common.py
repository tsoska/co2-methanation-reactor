"""Shared configuration, construction and physics for integral-Thiele reactors."""
from dataclasses import replace
import copy
import json
from pathlib import Path

import numpy as np

from src.models.reactor_2d.solvers.transient._enthalpy_rhs import EnthalpyErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._pellet_integral import IntegralThiele
from src.workflows.reactor_factory import build_reactor, options_from_config
from src.workflows.transient_simulation import read_config as read_legacy_config


def load_input(source):
    if isinstance(source, dict):
        return copy.deepcopy(source)
    return json.loads(Path(source).read_text())


def validate_initial_composition(value):
    species = ('CO2','H2','CH4','H2O','N2')
    if not isinstance(value,dict) or not value or set(value)-set(species):
        raise ValueError('Initial mole fractions must use CO2,H2,CH4,H2O,N2')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or v<0 for v in value.values()):
        raise ValueError('Initial mole fractions must be finite and nonnegative')
    if not np.isclose(sum(value.values()),1.,rtol=0,atol=1e-10):
        raise ValueError('Initial mole fractions must sum to one')
    return {k:float(value.get(k,0))/sum(value.values()) for k in species}


def validate_common(cfg):
    initial=cfg.pop('initial_mole_fractions',None)
    if initial is not None: initial=validate_initial_composition(initial)
    from src.chemistry.koschany import validate
    kinetic = cfg.get('kinetics', {})
    name = kinetic.get('model', 'project_default')
    if name not in ('project_default', 'koschany_lhhw'):
        raise ValueError(f'Unknown kinetic model: {name}')
    koschany = validate(kinetic) if name == 'koschany_lhhw' else None
    if koschany is not None:
        cfg['kinetics'] = {'catalyst_density_kg_m3': koschany['catalyst_density_kg_m3'],
                           'reversible': koschany['reversible']}
    else:
        cfg.get('kinetics', {}).pop('model', None)
    nz = cfg['reactor']['Nz']
    if type(nz) is not int or not 2 <= nz <= 2048:
        raise ValueError('Nz must be an integer in [2,2048]')
    if cfg['pellet']['film_mass_transfer']:
        raise ValueError('Pseudo-homogeneous mode assumes negligible external film resistance')
    if cfg['thermal']['initial_solid_temperature_K'] != cfg['feed']['temperature_K']:
        raise ValueError('Single initial temperature must equal the feed temperature')
    if cfg['boundary']['inlet_flow_mode'] != 'fixed_molar_flow':
        raise ValueError('The pseudo-homogeneous workflow uses fixed molar feed')
    # Reuse physical validation, replacing only legacy 2D grid bounds.
    cfg['reactor'].update(Nz=2,Nr=2)
    reference = cfg.pop('transport_reference', None)
    if reference is not None:
        if set(reference) != {'temperature_K', 'pressure_bar', 'mole_fractions'}:
            raise ValueError('transport_reference requires temperature_K, pressure_bar and mole_fractions')
        reference['mole_fractions'] = validate_initial_composition(reference['mole_fractions'])
        if not all(np.isfinite(reference[k]) and reference[k] > 0 for k in ('temperature_K','pressure_bar')):
            raise ValueError('Transport reference temperature and pressure must be positive')
    table = cfg['thermal'].pop('solid_cp_table_K_J_kg_K', None)
    dispersion = cfg.pop('axial_dispersion_model', 'scaled')
    if dispersion not in ('scaled', 'edwards_richardson'):
        raise ValueError('Unknown axial_dispersion_model')
    thermal_model = cfg.pop('axial_thermal_conductivity_model', None)
    if thermal_model is not None and thermal_model not in ('specchia', 'scaled'):
        raise ValueError('Unknown axial_thermal_conductivity_model')
    axial_transport = cfg.pop('transport', None)
    if axial_transport is not None:
        keys = {'axial_species_diffusivity_m2_s', 'axial_thermal_conductivity_W_m_K'}
        if not isinstance(axial_transport, dict) or set(axial_transport) != keys:
            raise ValueError('1D transport must specify exactly: ' + ', '.join(sorted(keys)))
        for key, value in axial_transport.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                raise ValueError('Invalid transport coefficient: ' + key)
    cfg = read_legacy_config(cfg)
    cfg['axial_dispersion_model'] = dispersion
    if thermal_model is not None:
        cfg['axial_thermal_conductivity_model'] = thermal_model
    if axial_transport is not None:
        cfg['transport'] = axial_transport
    if reference is not None:
        cfg['transport_reference'] = reference
    if table is not None:
        values = np.asarray(table, dtype=float)
        if (values.ndim != 2 or values.shape[1] != 2 or len(values) < 2
                or not np.all(np.isfinite(values)) or np.any(values <= 0)
                or np.any(np.diff(values[:, 0]) <= 0)):
            raise ValueError('Expected increasing [T_K, cp_J_kg_K] pairs with positive finite values')
        cfg['thermal']['solid_cp_table_K_J_kg_K'] = values.tolist()
    cfg['reactor']['Nz'] = nz
    if koschany is not None: cfg['kinetics'] = koschany
    if initial is not None: cfg['initial_mole_fractions']=initial
    return cfg


class IntegralThieleRHS(EnthalpyErgunEOSSpatialRHS):
    axial_dispersion_model = 'scaled'

    def _axial_dispersion_faces(self, vel):
        if self.axial_dispersion_model == 'scaled':
            return super()._axial_dispersion_faces(vel)
        molecular = self.flow.transport.reference[2] * self.flow.d_ratio
        molecular_face = 0.5 * (molecular[:-1] + molecular[1:])
        # Edwards and Richardson (1968), doi:10.1016/0009-2509(68)87056-3.
        # Interstitial velocity; the conservative flux separately includes voidage.
        speed = vel[1:-1].reshape(self.nz - 1, -1)
        speed_length = np.where(speed.real >= 0, speed, -speed) * self.d_particle / self.eps
        return 0.73 * molecular_face + 0.5 * speed_length**2 / (speed_length + 9.7 * molecular_face)

    def __init__(self, model, rate_function=None, initial_mole_fractions=None):
        settings = model.inputs.grid.transient_mol
        super().__init__(model, outlet_pressure_Pa=settings.outlet_pressure_Pa)
        self.pellet = IntegralThiele(model, settings.pellet_effective_diffusivity_m2_s,
                                     rate_function=rate_function)
        self.initial_mole_fractions = initial_mole_fractions

    def initial_fields(self):
        c,t=super().initial_fields()
        if self.initial_mole_fractions is not None:
            x=np.array([self.initial_mole_fractions[k] for k in self.model.species_order])
            if np.array_equal(x,self.flow.xin): return c,t
            # Preserve the same total concentration and hence P(z),T(z).
            c=x[:,None,None]*c.sum(axis=0)[None,:,:]
        return c,t

    def reaction_sources(self,c,temp,pressure_by_z=None):
        if not self.reaction_enabled:
            return np.zeros_like(c),np.zeros_like(temp)
        rates,self.last_eta,self.last_phi,self.last_intrinsic = self.pellet.evaluate(c,temp)
        self.last_rate_mol_m3_s=rates
        sources=(1-self.eps)*self.model.stoichiometric_vector[:,None,None]*rates[None,:,:]
        # Formation energies are already included in the conservative U balance.
        return sources,np.zeros_like(temp)


def build_common(cfg, operator_type):
    construction=copy.deepcopy(cfg)
    construction.pop("axial_dispersion_model")
    construction.pop('axial_thermal_conductivity_model', 'specchia')
    axial_transport = construction.pop('transport', None)
    construction.pop("initial_mole_fractions",None)
    rate_function=None
    if cfg['kinetics'].get('model') == 'koschany_lhhw':
        from src.chemistry.koschany import KoschanyRate
        from src.workflows.transient_simulation import PHYSICAL_DEFAULTS
        rate_function=KoschanyRate(cfg['kinetics'])
        construction['kinetics']={**PHYSICAL_DEFAULTS['kinetics'],
            'catalyst_density_kg_m3': cfg['kinetics']['catalyst_density_kg_m3'],
            'reversible': cfg['kinetics']['reversible']}
    reference = construction.pop('transport_reference', None)
    table = construction['thermal'].pop('solid_cp_table_K_J_kg_K', None)
    grid_mode = construction['reactor'].pop('radial_grid_mode', None)
    opts=options_from_config(construction)
    opts.update(pellet='none',film=False,energy_model='enthalpy')
    model=build_reactor(**opts)
    if grid_mode is not None:
        from src.numerics.grids.radial_grid import RadialGrid
        model.radial_grid = RadialGrid.graded(cfg['reactor']['Nr'], model.inputs.geometry.radius_m,
                                             grid_mode, cfg['reactor']['radial_stretch_power'])
        model.weights = model.radial_grid.area_weights
    # Use one internally consistent set of atomic weights in this new workflow.
    # The legacy rounded species masses give nu dot M = -1e-5 kg/mol.
    C,H,O,N=0.012011,0.001008,0.015999,0.014007
    masses={'CO2':C+2*O,'H2':2*H,'CH4':C+4*H,'H2O':2*H+O,'N2':2*N}
    for name,mass in masses.items():
        model.catalog.species[name]=replace(model.catalog.species[name],molecular_weight_kg_per_mol=mass)
    if axial_transport is not None:
        model.inputs = replace(model.inputs, grid=replace(model.inputs.grid,
            transport=replace(model.inputs.grid.transport, **axial_transport)))
    operator = operator_type(model,rate_function=rate_function,initial_mole_fractions=cfg.get("initial_mole_fractions"))
    if reference is not None:
        from src.chemistry import RGAS
        temp = reference['temperature_K']
        x = np.array([reference['mole_fractions'][name] for name in model.species_order])
        cref = x * reference['pressure_bar'] * 1e5 / (RGAS * temp)
        for transport in (operator.flow.transport, operator.pellet.transport):
            mu_feed, _, _ = transport.reference
            _, k_ref, d_ref = transport.evaluate(cref, temp)
            transport.reference = mu_feed, k_ref, d_ref
    if table is not None:
        operator.set_solid_cp_table(table)
    return cfg, model, operator


def output_times(tm):
    # Resolve the rapid start-up as well as the slower thermal evolution.
    early_end=min(0.1,tm['t_end_s'])
    return np.unique(np.r_[np.linspace(0,tm['t_end_s'],tm['outputs']),
                          np.geomspace(early_end*1e-5,early_end,31)])
