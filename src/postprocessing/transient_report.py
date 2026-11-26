"""Offline research report from the production `simulate` NPZ and JSON files.

No time integration or governing-equation changes.  FVM maps are unsmoothed
cell averages; kinetic rates at selected times are re-evaluated with the same
pellet solver (not inferred from temperature trends).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot
from src.models.reactor_2d.solvers.transient.wall_flux_diagnostics import wall_flux_snapshot
from src.workflows.reactor_factory import build_reactor, options_from_config
from src.workflows.transient_simulation import read_config


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _load(npz_path, json_path):
    npz_path = Path(npz_path)
    if json_path is None:
        json_path = npz_path.with_suffix('.json')
    json_path = Path(json_path)
    if not json_path.is_file():
        raise FileNotFoundError(
            f'Missing simulation metadata JSON: {json_path}. '
            'The report requires the matching .json and .npz files; '
            'the .npz alone does not contain all model settings. '
            'Do not rerun the 5-second BDF solely to fix this: restore the JSON from backup.'
        )
    summary = json.loads(json_path.read_text(encoding='utf-8'))
    if summary.get('model') != 'transient_2d_heterogeneous_co2_methanation':
        raise ValueError('Expected consolidated `simulate` JSON, not a convergence-study JSON')
    config = summary['configuration']
    # Validate even when reading a previously generated output.
    import tempfile
    with tempfile.TemporaryDirectory() as tempdir:
        cfg_file = Path(tempdir) / 'configuration.json'
        cfg_file.write_text(json.dumps(config), encoding='utf-8')
        config = read_config(cfg_file)
    with np.load(npz_path, allow_pickle=False) as npz:
        required = {'time_s','z_m','r_m','r_edges_m','Tg_history_K','Ts_history_K',
                    'C_CO2_history_mol_m3','C_H2_history_mol_m3',
                    'C_CH4_history_mol_m3','C_H2O_history_mol_m3','C_N2_history_mol_m3'}
        missing = required - set(npz.files)
        if missing:
            raise ValueError(f'Consolidated simulation NPZ missing keys: {sorted(missing)}')
        values = {name: np.asarray(npz[name], dtype=float) for name in required}
    t=values['time_s']; nz=config['reactor']['Nz']; nr=config['reactor']['Nr']
    if t.ndim != 1 or len(t)<2 or not np.all(np.isfinite(t)) or not np.all(np.diff(t)>0):
        raise ValueError('Expected strictly increasing finite time_s')
    for k in ('Tg_history_K','Ts_history_K'):
        if values[k].shape != (len(t),nz,nr):
            raise ValueError(f'{k} shape disagrees with config grid')
    for name in ('CO2','H2','CH4','H2O','N2'):
        if values[f'C_{name}_history_mol_m3'].shape != (len(t),nz,nr):
            raise ValueError(f'Invalid history shape for {name}')
    if (values['z_m'].shape != (nz,) or values['r_m'].shape != (nr,)
        or values['r_edges_m'].shape != (nr+1,)
        or not np.all(np.diff(values['r_edges_m'])>0)):
        raise ValueError('Malformed FVM coordinates')
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError('Non-finite values in simulation output')
    if not np.isclose(t[-1],config['time']['t_end_s'],rtol=1e-8,atol=1e-12):
        raise ValueError('Output time does not match configuration')
    return config, summary, values


def _build_model(config):
    # Must use the same physical conditions as `simulate`, otherwise offline
    # heat loss and reaction rates would silently belong to a different case.
    return build_reactor(**options_from_config(config))


def _save_plots(folder, data, model, op, history, rates, axial, radial_profiles):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=data['time_s']; z=data['z_m']; r=data['r_m']
    edges=data['r_edges_m']
    z_edges=np.linspace(0,float(model.inputs.geometry.length_m),len(z)+1)
    def save(fig, name):
        fig.savefig(folder/name, dpi=180)
        plt.close(fig)

    # Temporal histories.
    fig,axs=plt.subplots(2,1,figsize=(9,7),constrained_layout=True)
    axs[0].plot(t,history['Ts_max_K']-273.15,label='Solid max')
    axs[0].plot(t,history['Tg_max_K']-273.15,label='Gas max')
    axs[0].plot(t,history['Ts_volume_mean_K']-273.15,'--',label='Solid volume mean')
    axs[0].plot(t,history['Tg_volume_mean_K']-273.15,'--',label='Gas volume mean')
    axs[0].set(ylabel='Temperature (°C)',title='Thermal transient')
    axs[0].legend()
    axs[1].plot(t,history['dTs_max_dt_K_s'],label='d(max Ts)/dt')
    axs[1].plot(t,history['dTg_max_dt_K_s'],label='d(max Tg)/dt')
    axs[1].set(xlabel='Time (s)',ylabel='K/s',title='Rate of change of peak temperature')
    axs[1].legend()
    for a in axs:a.grid(alpha=0.25)
    save(fig,'01_temperature_history.png')

    fig,axs=plt.subplots(3,1,figsize=(9,10),constrained_layout=True)
    axs[0].plot(t,history['CO2_inlet_FVM_mol_s'],label='CO2 inlet, FV')
    axs[0].plot(t,history['CO2_outlet_FVM_mol_s'],label='CO2 outlet, FV')
    if len(rates.get('time_s',[])):
        axs[0].plot(rates['time_s'],rates['CO2_reaction_consumption_mol_s'],'o-',
                    label='CO2 reaction consumption (sampled)')
    axs[0].set(ylabel='mol/s',title='CO2 boundary fluxes and true chemical sink')
    axs[0].legend()
    axs[1].plot(t,100*history['CO2_boundary_deficit'])
    axs[1].set(ylabel='%',title='CO2 outlet boundary deficit (includes transient storage)')
    axs[2].plot(t,history['CO2_inventory_mol'])
    axs[2].set(xlabel='Time (s)',ylabel='mol',title='CO2 stored in bed gas')
    for a in axs:a.grid(alpha=0.25)
    save(fig,'02_co2_history.png')

    if len(rates.get('time_s',[])):
        fig,axs=plt.subplots(2,1,figsize=(9,7),constrained_layout=True)
        axs[0].plot(rates['time_s'],rates['peak_rate_mol_m3cat_s'],'o-',label='Maximum pellet rate')
        axs[0].set(ylabel='mol/(m3 catalyst s)',title='Re-evaluated pellet reaction rate (sampled times)')
        axs[1].plot(rates['time_s'],rates['CO2_reaction_consumption_mol_s'],'o-',label='Integrated CO2 sink')
        axs[1].set(xlabel='Time (s)',ylabel='mol/s',title='Reaction sink (not boundary deficit)')
        for a in axs:a.grid(alpha=.25)
        save(fig,'03_reaction_rate_samples.png')

    fig,axs=plt.subplots(2,1,figsize=(9,7),constrained_layout=True)
    axs[0].plot(t,history['wall_heat_loss_W'])
    axs[0].set(ylabel='W',title='Heat removed through cylindrical wall (positive outward)')
    axs[1].plot(z, history['wall_flux_final_W_m2'], marker='o')
    axs[1].set(xlabel='z (m)',ylabel='W/m2',title='Final local wall heat flux')
    for a in axs:a.grid(alpha=.25)
    save(fig,'04_wall_heat_loss.png')

    fields=[('Ts_history_K','Solid temperature Ts','°C'),
            ('Tg_history_K','Gas temperature Tg','°C'),
            ('C_CO2_history_mol_m3','CO2 concentration','mol/m3'),
            ('C_CH4_history_mol_m3','CH4 concentration','mol/m3')]
    fig,axs=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for ax,(key,title,unit) in zip(axs.ravel(),fields):
        pc=ax.pcolormesh(z_edges,edges,data[key][-1].T-(273.15 if key.startswith(('Ts_', 'Tg_')) else 0.0),shading='flat')
        ax.set(title=title,xlabel='Axial position z (m)',ylabel='Radius r (m)')
        fig.colorbar(pc,ax=ax,label=unit)
    save(fig,'05_final_2d_maps.png')

    fig,axs=plt.subplots(2,1,figsize=(9,7),constrained_layout=True)
    axs[0].plot(z,axial['Ts_mean_K']-273.15,label='Solid')
    axs[0].plot(z,axial['Tg_mean_K']-273.15,label='Gas')
    axs[0].set(ylabel='°C',title='Final axial temperature: annulus-area weighted')
    axs[0].legend()
    axs[1].plot(z,axial['C_CO2_mean_mol_m3'],label='CO2')
    axs[1].plot(z,axial['C_CH4_mean_mol_m3'],label='CH4')
    axs[1].set(xlabel='Axial z (m)',ylabel='mol/m3',title='Final radial-average gas concentrations')
    axs[1].legend()
    for a in axs:a.grid(alpha=.25)
    save(fig,'06_final_axial_profiles.png')

    fig,axs=plt.subplots(2,1,figsize=(9,7),constrained_layout=True)
    for z_label,rec in radial_profiles.items():
        axs[0].plot(r,rec['Ts_K']-273.15,marker='.',label=f'z={float(z_label):.3f} m: Ts')
        axs[0].plot(r,rec['Tg_K']-273.15,ls='--',label=f'z={float(z_label):.3f} m: Tg')
        axs[1].plot(r,rec['C_CO2_mol_m3'],marker='.',label=f'z={float(z_label):.3f} m')
    axs[0].set(ylabel='°C',title='Final radial temperature profiles (FV centres)')
    axs[1].set(xlabel='Radius r (m)',ylabel='mol/m3',title='Final radial CO2 concentration profiles')
    for a in axs: a.legend(fontsize=8);a.grid(alpha=.25)
    save(fig,'07_final_radial_profiles.png')


def create_report(input_npz, *, output_dir=None, json_path=None, plots=True,
                  kinetic_samples=9, audit_samples=3):
    """Generate research figures and exact discrete budgets from saved histories.

    Reconstructs the *same* reactor configuration without running BDF. The
    expensive pellet reaction is recomputed at `kinetic_samples` actual saved
    times. These are discrete samples, not a continuous rate trace.
    """
    if type(kinetic_samples) is not int or kinetic_samples < 0:
        raise ValueError('kinetic_samples must be a nonnegative integer')
    if type(audit_samples) is not int or audit_samples < 0:
        raise ValueError('audit_samples must be a nonnegative integer')
    if kinetic_samples == 0:
        # Exact independent audits require evaluating the same expensive pellet closure.
        audit_samples = 0
    input_npz=Path(input_npz)
    config, input_summary, data = _load(input_npz,json_path)
    folder=Path(output_dir) if output_dir is not None else input_npz.parent/'report'
    folder.mkdir(parents=True,exist_ok=True)
    model=_build_model(config)
    op=TwoTemperatureErgunEOSSpatialRHS(model)
    t=data['time_s']; ts=data['Ts_history_K']; tg=data['Tg_history_K']
    nz,nr=ts.shape[1:]
    if (not np.allclose(data['z_m'],op.z,rtol=0,atol=1e-10)
        or not np.allclose(data['r_m'],op.r,rtol=0,atol=1e-10)
        or not np.allclose(data['r_edges_m'],op.r_edges,rtol=0,atol=1e-10)):
        raise ValueError('NPZ mesh does not match reactor configuration')
    rings=np.pi*np.diff(op.r_edges**2)
    volumes=np.broadcast_to(rings[None,:]*op.dz,(nz,nr))
    volume_total=float(np.sum(volumes))
    c_by_name={name:data[f'C_{name}_history_mol_m3'] for name in model.species_order}
    c_all=np.stack([c_by_name[name] for name in model.species_order],axis=1)
    index_co2=model.species_order.index('CO2')
    species_inventory = op.eps*np.sum(c_all[:,:,:,:]*volumes[None,None,:,:],axis=(2,3))
    co2_inventory=species_inventory[:,index_co2]
    wall_flux=op.wall_h_eff*(ts[:,:,-1]-op.twall)
    wall_q=np.sum(wall_flux,axis=1)*(2*np.pi*float(op.r_edges[-1])*op.dz)
    total_wall_area=2*np.pi*float(op.r_edges[-1])*nz*op.dz
    # Exact FVM boundary fluxes are cheap to recover; no pellet kinetics needed.
    co2_in=np.empty(len(t));co2_out=np.empty(len(t))
    for k in range(len(t)):
        snap=op.flow.snapshot(c_all[k],tg[k])
        adv, axial_diff, _=op._transport_fluxes(c_all[k],snap.face_velocity_m_s)
        co2_in[k] = np.sum((adv[index_co2,0]+axial_diff[index_co2,0])*rings)
        co2_out[k] = np.sum((adv[index_co2,-1]+axial_diff[index_co2,-1])*rings)
    if np.any(co2_in <= 0):
        raise ValueError('CO2 inlet flux must be positive for boundary deficit')
    flat_ts=np.argmax(ts.reshape(len(t),-1),axis=1)
    iz,ir=np.divmod(flat_ts,nr)
    sz=data['z_m'][iz]; sr=data['r_m'][ir]
    history={
        'time_s':t,
        'Ts_max_K':np.max(ts,axis=(1,2)),
        'Tg_max_K':np.max(tg,axis=(1,2)),
        'Ts_volume_mean_K':np.sum(ts*volumes[None,:,:],axis=(1,2))/volume_total,
        'Tg_volume_mean_K':np.sum(tg*volumes[None,:,:],axis=(1,2))/volume_total,
        'dTs_max_dt_K_s':np.gradient(np.max(ts,axis=(1,2)),t),
        'dTg_max_dt_K_s':np.gradient(np.max(tg,axis=(1,2)),t),
        'hotspot_Ts_z_m':sz,
        'hotspot_Ts_r_m':sr,
        'CO2_inventory_mol':co2_inventory,
        'CO2_inlet_FVM_mol_s':co2_in,
        'CO2_outlet_FVM_mol_s':co2_out,
        'CO2_boundary_deficit':(co2_in-co2_out)/co2_in,
        'wall_heat_loss_W':wall_q,
        'mean_outward_wall_flux_W_m2':wall_q/total_wall_area,
        'wall_flux_final_W_m2':wall_flux[-1],
    }

    area_weight=rings/rings.sum()
    axial={
        'z_m': data['z_m'],
        'Ts_mean_K':np.sum(ts[-1]*area_weight[None,:],axis=1),
        'Tg_mean_K':np.sum(tg[-1]*area_weight[None,:],axis=1),
        'C_CO2_mean_mol_m3':np.sum(c_by_name['CO2'][-1]*area_weight[None,:],axis=1),
        'C_CH4_mean_mol_m3':np.sum(c_by_name['CH4'][-1]*area_weight[None,:],axis=1),
        'wall_flux_W_m2':wall_flux[-1],
    }
    radials={}
    for fraction in (0.25,0.50,0.75):
        idx=int(np.argmin(np.abs(data['z_m']/float(model.inputs.geometry.length_m)-fraction)))
        label=f'{data["z_m"][idx]:.8f}'
        radials[label]={
            'Ts_K':ts[-1,idx].copy(),
            'Tg_K':tg[-1,idx].copy(),
            'C_CO2_mol_m3':c_by_name['CO2'][-1,idx].copy(),
        }
    # Full final radial field by axial FV cell, with a consistent 2D layout.
    table={'z_m':np.repeat(data['z_m'],nr),
           'r_m':np.tile(data['r_m'],nz),
           'Ts_K':ts[-1].ravel(),
           'Tg_K':tg[-1].ravel()}
    for name in model.species_order:
        table[f'C_{name}_mol_m3']=c_by_name[name][-1].ravel()

    kinetic = {}
    kinetic_indices=np.unique(np.linspace(0,len(t)-1,min(kinetic_samples,len(t)),dtype=int)) if kinetic_samples else np.array([],dtype=int)
    audit_indices=set(np.unique(np.linspace(0,len(t)-1,min(audit_samples,len(t)),dtype=int))) if audit_samples else set()
    if audit_indices:
        kinetic_indices=np.unique(np.concatenate((kinetic_indices,np.fromiter(audit_indices,dtype=int))))
    observations=[]; audits=[]
    for k in kinetic_indices:
        k=int(k)
        dc,_,_=op.terms_two_temperature(c_all[k],tg[k],ts[k])
        rate=np.asarray(op.last_rate_mol_m3_s,dtype=float)
        # The CO2 stoichiometric coefficient is -1 in methanation.
        co2_factor=-float(model.stoichiometric_vector[index_co2])
        reaction_consumption=float((1-op.eps)*co2_factor*np.sum(rate*volumes))
        inventory_rate=float(op.eps*np.sum(dc[index_co2]*volumes))
        co2_defect=float(co2_in[k]-co2_out[k]-reaction_consumption-inventory_rate)
        observations.append({
            'time_s':float(t[k]),
            'peak_rate_mol_m3cat_s':float(np.max(rate)),
            'CO2_reaction_consumption_mol_s':reaction_consumption,
            'CO2_inventory_rate_RHS_mol_s':inventory_rate,
            'CO2_balance_defect_mol_s':co2_defect,
        })
        if k in audit_indices:
            budget=audit_two_temperature_snapshot(op,c_all[k],tg[k],ts[k])
            audits.append({
                'time_s':float(t[k]),
                'max_species_balance_defect_mol_s':float(np.max(np.abs(budget.species_balance_rate_error_mol_s))),
                'total_energy_balance_defect_W':float(budget.total_energy_balance_rate_error_W),
                'wall_heat_flow_W':float(budget.wall_heat_flow_W),
            })
    if observations:
        kinetic={key:np.asarray([x[key] for x in observations],dtype=float) for key in observations[0]}
    # Final wall flux uses exact RHS Robin coefficient; compare integrated losses.
    wall_final=wall_flux_snapshot(ts[-1],op)
    if not np.isclose(wall_final['wall_heat_loss_W'],wall_q[-1],atol=1e-8,rtol=1e-12):
        raise RuntimeError('Wall heat rate does not match wall flux integral')

    endpoint=input_summary['endpoint']
    discrepancy={}
    for key, val in (
        ('Ts_max_K',history['Ts_max_K'][-1]),
        ('Tg_max_K',history['Tg_max_K'][-1]),
        ('CO2_fvm_boundary_deficit',history['CO2_boundary_deficit'][-1]),
        ('CO2_inventory_mol',history['CO2_inventory_mol'][-1])):
        discrepancy[key] = float(val - endpoint[key])
        if not np.isclose(val,endpoint[key],atol=1e-8,rtol=1e-8):
            raise ValueError(f'Offline {key} does not reproduce simulation endpoint')

    rate_discrepancy = None
    if observations and np.isclose(observations[-1]['time_s'],t[-1]):
        rate_discrepancy = float(observations[-1]['peak_rate_mol_m3cat_s']
                                 - endpoint['rate_max_mol_m3cat_s'])

    report={
        'model':'transient_reactor_postprocessing',
        'source_npz':str(input_npz),
        'source_json':str(json_path if json_path else input_npz.with_suffix('.json')),
        'configuration':config,
        'sampling':{'times_in_npz':len(t), 'kinetic_time_samples':len(observations),
                    'energy_audit_time_samples':len(audits)},
        'final':{'time_s':float(t[-1]), 'Tg_max_K':float(history['Tg_max_K'][-1]),
                 'Ts_max_K':float(history['Ts_max_K'][-1]),
                 'solid_hotspot_z_m':float(sz[-1]), 'solid_hotspot_r_m':float(sr[-1]),
                 'CO2_inlet_FVM_mol_s':float(co2_in[-1]), 'CO2_outlet_FVM_mol_s':float(co2_out[-1]),
                 'CO2_boundary_deficit':float(history['CO2_boundary_deficit'][-1]),
                 'wall_heat_loss_W':float(wall_q[-1]),
                 'peak_rate_mol_m3cat_s':(float(kinetic['peak_rate_mol_m3cat_s'][-1])
                     if observations and np.isclose(kinetic['time_s'][-1],t[-1]) else None)},
        'comparison_to_saved_endpoint':{**discrepancy,
            'rate_max_mol_m3cat_s':rate_discrepancy},
        'wall_robin_final':wall_final,
        'sampled_kinetics_and_co2_balance':observations,
        'sampled_energy_audits':audits,
        'limitations':[
            'FVM maps show unsmoothed cell-average values; they are not physical particle-resolved fields.',
            'Reaction rates and exact balance rates are RE-EVALUATED only at marked sampled times.',
            'CO2 boundary deficit includes transient storage and is NOT reaction conversion.',
            'Temperature derivative from saved peak values is a finite difference, not dT/dt at a fixed cell.',
            'Numerical conservation does not establish experimental validation or long-time grid independence.',
            'Quasi-steady isothermal pellet closure, approximate Ergun/EOS flow, and limited transport physics remain.',
        ],
    }
    # All time-dependent quantities live in ONE workbook alongside the NPZ/JSON.
    # Derive means from actual 2D FV fields so even an un-repaired older NPZ
    # (with Nz-times-too-large stored mean traces) exports correct values.
    from src.postprocessing.excel_export import (
        write_numeric_workbook, archive_old_csv_files,
    )
    flat_tg=np.argmax(tg.reshape(len(t),-1),axis=1)
    gas_iz,gas_ir=np.divmod(flat_tg,nr)
    history_columns = {
        'time_s':t,
        'Tg_max_K':history['Tg_max_K'],
        'Ts_max_K':history['Ts_max_K'],
        'Tg_mean_K':history['Tg_volume_mean_K'],
        'Ts_mean_K':history['Ts_volume_mean_K'],
        'dTg_max_dt_K_s':history['dTg_max_dt_K_s'],
        'dTs_max_dt_K_s':history['dTs_max_dt_K_s'],
        'hotspot_Tg_z_m':data['z_m'][gas_iz],
        'hotspot_Tg_r_m':data['r_m'][gas_ir],
        'hotspot_Ts_z_m':history['hotspot_Ts_z_m'],
        'hotspot_Ts_r_m':history['hotspot_Ts_r_m'],
        'CO2_inventory_mol':history['CO2_inventory_mol'],
        'CO2_inlet_FVM_mol_s':history['CO2_inlet_FVM_mol_s'],
        'CO2_outlet_FVM_mol_s':history['CO2_outlet_FVM_mol_s'],
        'CO2_boundary_deficit':history['CO2_boundary_deficit'],
        'wall_heat_loss_W':history['wall_heat_loss_W'],
        'mean_outward_wall_flux_W_m2':history['mean_outward_wall_flux_W_m2'],
    }
    history_xlsx=write_numeric_workbook(
        input_npz.with_name(input_npz.stem+'_history.xlsx'),
        {'Simulation History':history_columns},
    )
    radial_table={'z_m':np.concatenate([np.full(nr,float(zval)) for zval in
                                      [float(key) for key in radials]]),
                  'r_m':np.tile(data['r_m'],len(radials)),
                  'Ts_K':np.concatenate([profile['Ts_K'] for profile in radials.values()]),
                  'Tg_K':np.concatenate([profile['Tg_K'] for profile in radials.values()]),
                  'C_CO2_mol_m3':np.concatenate([profile['C_CO2_mol_m3']
                                               for profile in radials.values()])}
    # Only scientifically distinct report tables; time history is not duplicated.
    report_tables = {
        'Summary': {'Quantity':list(report['final']), 'Value':list(report['final'].values())},
        'Final Axial':axial,
        'Final Cells':table,
        'Final Radial':radial_table,
    }
    if observations:
        report_tables['Kinetic Samples']=kinetic
    if audits:
        report_tables['Energy Audits']={
            name:np.asarray([sample[name] for sample in audits],dtype=float)
            for name in audits[0]
        }
    report_xlsx=write_numeric_workbook(folder/'reactor_report.xlsx',report_tables)
    # Previous versions wrote five CSV copies of these Excel sheets. Preserve
    # pre-existing CSVs in legacy_csv/ rather than silently deleting user files.
    archive_old_csv_files(folder, [
        'time_history.csv','final_axial_profiles.csv','final_cells.csv',
        'sampled_kinetics_and_co2_budget.csv',
    ])
    archive_old_csv_files(input_npz.parent,[input_npz.stem+'_history.csv'])
    (folder/'report_summary.json').write_text(json.dumps(_plain(report),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    lines=[
      '# Transient CO2 methanation — research report',
      '',
      f'**Time:** {t[-1]:.5g} s · **Reactor mesh:** {nz}×{nr} · **Pellet shells:** {config["pellet"]["shells"]}',
      '',
      '| Quantity | Final value |', '|---|---:|',
      f'| Solid peak Ts | {history["Ts_max_K"][-1]:.6f} K |',
      f'| Gas peak Tg | {history["Tg_max_K"][-1]:.6f} K |',
      f'| CO2 boundary deficit (not reaction conversion) | {100*history["CO2_boundary_deficit"][-1]:.4f}% |',
      f'| Wall heat removed, positive outward | {wall_q[-1]:.6f} W |',
      f'| CO2 FV inlet flow | {co2_in[-1]:.8f} mol/s |',
      f'| CO2 FV outlet flow | {co2_out[-1]:.8f} mol/s |',
    ]
    if observations and np.isclose(observations[-1]['time_s'],t[-1]):
        lines.extend([
          f'| Peak pellet rate (re-evaluated) | {observations[-1]["peak_rate_mol_m3cat_s"]:.6f} mol/(m³cat s) |',
          f'| Actual CO2 reaction consumption | {observations[-1]["CO2_reaction_consumption_mol_s"]:.8f} mol/s |',
          f'| CO2 accumulation rate from RHS | {observations[-1]["CO2_inventory_rate_RHS_mol_s"]:.8f} mol/s |',
          f'| CO2 discrete budget defect | {observations[-1]["CO2_balance_defect_mol_s"]:.3e} mol/s |',
        ])
    lines.extend(['',
      '## Interpretations and limits',
      '- `CO2 boundary deficit = (inlet - outlet)/inlet` includes accumulation during transients.',
      '- Rate and exact RHS balance values are evaluated only at **sampled times**.',
      '- Wall heat loss is computed from the **discrete Robin law used by the solver**.',
      '- Final 2D maps show **FV cell averages** without interpolation or artificial smoothing.',
      '- Correct conservation is numerical verification, **not experimental validation**.',
      '- A single simulation does not establish grid/time/pellet convergence.',
      '',
      '## Output files',
      f'- `{history_xlsx.name}`: unique time-history Excel workbook next to the NPZ/JSON.',
      '- `reactor_report.xlsx`: numeric Excel sheets Summary, Final Axial, Final Cells, Final Radial,',
      '  Kinetic Samples and Energy Audits (last two only when sampling is enabled).',
      '- `report_summary.json`: machine-readable endpoint, conservation and audit data.',
      '- `01_...png` to `07_...png`: report figures (when plots enabled).',
      '- `legacy_csv/`: pre-existing legacy CSV copies are archived here, never silently deleted.',
    ])
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if plots:
        _save_plots(folder,data,model,op,history,kinetic,axial,radials)
    print(f'Excel time history: {history_xlsx}', flush=True)
    print(f'Excel report: {report_xlsx}', flush=True)
    print(f'Postprocessing report: {folder} ({len(t)} times, '
          f'{len(observations)} kinetic snapshots, {len(audits)} energy audits)',flush=True)
    return report


__all__=['create_report']
