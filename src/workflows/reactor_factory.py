"""Production construction of the heterogeneous two-temperature 2D reactor.

Physical parameter values are retained from the verified original implementation.
This module is independent of historical demonstration scripts.
"""
from __future__ import annotations
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel

def build_reactor(pellet='spherical_fvm',film=False, nr_pellet=4, fast_kinetics=True, fast_jacobian=False, grid=2, warm_start=False,
          t_end_s=0.0002, n_time_outputs=2, max_step_s=0.0002, time_rtol=1e-5, time_atol=1e-7,
          inlet_flow_mode='fixed_pressure', outlet_pressure_Pa=None, nz=None, nr=None,
          radial_stretch_power=1.0, *, length_m=2.0, diameter_m=0.025,
          bed_porosity=0.42, particle_diameter_m=0.002,
          inlet_pressure_bar=20.0, inlet_temperature_K=550.0,
          inlet_total_molar_flow_mol_s=0.2, inlet_mole_fractions=None,
          coolant_temperature_K=500.0, wall_heat_transfer_W_m2_K=350.0,
          initial_solid_temperature_K=550.0, gas_solid_heat_transfer_W_m3_K=1e5,
          gas_solid_mass_transfer_m_s=0.002, pellet_effective_diffusivity_m2_s=1e-7,
          catalyst_density_kg_m3=1244.0, kinetics_k0_mol_per_m3_s_atm_order=18000.0,
          kinetics_activation_energy_J_mol=70000.0, kinetics_reaction_order=0.15,
          kinetics_reversible=True, energy_model='two_temperature'):
    cfg=FullChemistry2DConfig.from_flat(
        solver_type='transient_mol',algorithm_mode='normal',
        Nz=grid if nz is None else int(nz), Nr=grid if nr is None else int(nr),
        radial_discretization='fvm',radial_stretch_power=radial_stretch_power,
        flow_model='ergun_eos',energy_model=energy_model,
        inlet_flow_mode=inlet_flow_mode,outlet_pressure_Pa=outlet_pressure_Pa,
        reaction_enabled=True,gas_solid_heat_transfer_W_m3_K=gas_solid_heat_transfer_W_m3_K,
        reaction_energy_split='donor_enthalpy',initial_solid_temperature_K=initial_solid_temperature_K,
        mass_transfer_model='film' if film else 'none',gas_solid_mass_transfer_m_s=gas_solid_mass_transfer_m_s,
        pellet_model=pellet,pellet_effective_diffusivity_m2_s=pellet_effective_diffusivity_m2_s,
        pellet_fvm_radial_cells=nr_pellet,pellet_fvm_fast_kinetics=fast_kinetics,
        pellet_fvm_fast_jacobian=fast_jacobian,
        pellet_fvm_warm_start=warm_start,
        t_start_s=0.,t_end_s=t_end_s,n_time_outputs=n_time_outputs,
        time_solver_method='BDF',time_solver_rtol=time_rtol,time_solver_atol=time_atol,
        time_solver_max_step_s=max_step_s)
    return FullChemistry2DReactorModel.from_reactor_params(
        MethanationReactorParams(
            P0=inlet_pressure_bar*1e5,T0=inlet_temperature_K,
            Ftot0=inlet_total_molar_flow_mol_s,
            **({} if inlet_mole_fractions is None else {
                'yCO2_0': inlet_mole_fractions['CO2'],
                'yH2_0': inlet_mole_fractions['H2'],
                'yCH4_0': inlet_mole_fractions['CH4'],
                'yH2O_0': inlet_mole_fractions['H2O'],
                'yN2_0': inlet_mole_fractions['N2'],
            }),
            eps_bed=bed_porosity,dp=particle_diameter_m,
            T_cool=coolant_temperature_K,h_wall=wall_heat_transfer_W_m2_K,
            catalyst_density_kg_per_m3=catalyst_density_kg_m3,
            k0_mol_per_m3_s_atm_order=kinetics_k0_mol_per_m3_s_atm_order,
            activation_energy_J_per_mol=kinetics_activation_energy_J_mol,
            reaction_order=kinetics_reaction_order,reversible=kinetics_reversible),
        length_m,diameter_m,config_2d=cfg)




def options_from_config(config):
    """Map validated JSON settings to the production model constructor.

    Shared by simulation and *offline report* to prevent reconstructing a
    physically different model when recalculating reaction/wall fluxes.
    """
    r=config['reactor']; f=config['feed']; c=config['cooling']
    pel=config['pellet']; thermal=config['thermal']; kinetic=config['kinetics']
    bc=config['boundary']; time=config['time']
    return dict(
        grid=r['Nz'],nz=r['Nz'],nr=r['Nr'],
        radial_stretch_power=r['radial_stretch_power'],
        length_m=r['length_m'],diameter_m=r['diameter_m'],
        bed_porosity=r['bed_porosity'],particle_diameter_m=r['particle_diameter_m'],
        inlet_pressure_bar=f['pressure_bar'],inlet_temperature_K=f['temperature_K'],
        inlet_total_molar_flow_mol_s=f['total_molar_flow_mol_s'],
        inlet_mole_fractions=f['mole_fractions'],
        coolant_temperature_K=c['temperature_K'],
        wall_heat_transfer_W_m2_K=c['wall_heat_transfer_W_m2_K'],
        nr_pellet=pel['shells'],film=pel['film_mass_transfer'],
        pellet_effective_diffusivity_m2_s=pel['effective_diffusivity_m2_s'],
        gas_solid_mass_transfer_m_s=pel['gas_solid_mass_transfer_m_s'],
        initial_solid_temperature_K=thermal['initial_solid_temperature_K'],
        gas_solid_heat_transfer_W_m3_K=thermal['gas_solid_heat_transfer_W_m3_K'],
        catalyst_density_kg_m3=kinetic['catalyst_density_kg_m3'],
        kinetics_k0_mol_per_m3_s_atm_order=kinetic['k0_mol_per_m3_s_atm_order'],
        kinetics_activation_energy_J_mol=kinetic['activation_energy_J_mol'],
        kinetics_reaction_order=kinetic['reaction_order'],
        kinetics_reversible=kinetic['reversible'],
        pellet='spherical_fvm',fast_kinetics=True,fast_jacobian=True,warm_start=True,
        inlet_flow_mode=bc['inlet_flow_mode'],
        outlet_pressure_Pa=None if bc['outlet_pressure_bar'] is None else bc['outlet_pressure_bar']*1e5,
        t_end_s=time['t_end_s'],n_time_outputs=time['outputs'],
        time_rtol=time['rtol'],time_atol=time['atol'],max_step_s=time['max_step_s'],
    )
