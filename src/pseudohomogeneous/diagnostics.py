"""Diagnostics evaluated on the saved physical states."""
import numpy as np
from src.chemistry import RGAS


def energy_fluxes(op, t, dc, dt, velocity, adv, dax):
    enthalpy, _ = op.thermo(t)
    storage = op.last_energy_terms['solid_and_gas_cv'] * dt + op.eps * np.sum(
        (enthalpy - RGAS * t[None, :, :]) * dc, axis=0)
    t_adv, t_disp, _ = op._temperature_faces(t, velocity)
    h_adv, _ = op.thermo(t_adv)
    h_disp, _ = op.thermo(t_disp)
    return storage, np.sum(h_adv * adv + h_disp * dax, axis=0)


def diagnostics_1d(model, op, times, C, T):
    nt=len(times); eta=np.empty_like(T); phi=np.empty_like(T); rate=np.empty_like(T)
    pressure=np.empty_like(T); velocity=np.empty((nt,op.nz+1))
    pin=np.empty(nt); fout=np.empty(nt); inventory=np.empty(nt); reacted=np.empty(nt)
    mass_defect=np.empty(nt); energy_defect=np.empty(nt); wall=np.empty(nt)
    area=model.inputs.geometry.cross_section_area_m2; vol=area*op.dz
    mw=op.flow.masses
    for j in range(nt):
        c=C[j,:,:,None]; t=T[j,:,None]
        dc,dt=op.terms(c,t)
        eta[j]=op.last_eta[:,0]; phi[j]=op.last_phi[:,0]; rate[j]=op.last_rate_mol_m3_s[:,0]
        snap=op.last_flow_snapshot
        pressure[j]=snap.axial_pressure_Pa; velocity[j]=snap.face_velocity_m_s; pin[j]=snap.inlet_pressure_Pa
        adv,dax,rad=op._transport_fluxes(c,snap.face_velocity_m_s); flux=adv+dax
        fout[j]=area*flux[0,-1,0]
        inventory[j]=op.eps*vol*C[j,0].sum()
        reacted[j]=(1-op.eps)*vol*rate[j].sum()
        # Independent telescoping mass check with molecular weights.
        mass_storage=op.eps*vol*np.sum(dc*mw[:,None,None])
        net_mass=area*np.sum(mw*(flux[:,0,0]-flux[:,-1,0]))
        mass_defect[j]=mass_storage-net_mass
        dU, hf = energy_fluxes(op, t, dc, dt, snap.face_velocity_m_s, adv, dax)
        wall[j]=vol*np.sum(op.last_energy_terms['wall_W_m3'])
        # zero conductive boundary flux at both ends in fixed-molar-flow mode
        energy_defect[j]=vol*np.sum(dU)-(area*(hf[0,0]-hf[-1,0])+wall[j])
    fin=op.flow.nominal_molar_flow_mol_s*op.flow.xin[0]
    history={'time_s':times,'T_max_K':T.max(axis=1),'T_mean_K':T.mean(axis=1),
             'T_outlet_cell_K':T[:,-1],'CO2_boundary_deficit':1-fout/fin,
             'CO2_reaction_rate_over_feed':reacted/fin,'CO2_inventory_mol':inventory,
             'CO2_outlet_mol_s':fout,'eta_min':eta.min(axis=1),'eta_max':eta.max(axis=1),
             'inlet_pressure_bar':pin/1e5,'wall_heat_into_bed_W':wall,
             'mass_balance_residual_kg_s':mass_defect,'energy_balance_residual_W':energy_defect}
    arrays={'time_s':times,'z_m':op.z,'T_K':T,'C_mol_m3':C,'eta':eta,'phi_R':phi,
            'rate_mol_m3cat_s':rate,'pressure_Pa':pressure,'velocity_faces_m_s':velocity,**history}
    final={'z_m':op.z,'T_K':T[-1],'eta':eta[-1],'phi_R':phi[-1],'pressure_bar':pressure[-1]/1e5}
    for i,name in enumerate(model.species_order):final['C_'+name+'_mol_m3']=C[-1,i]
    return arrays, {'History':history,'Final profiles':final}


def diagnostics_2d(model, op, times, C, T):
    nt=len(times); eta=np.empty_like(T); phi=np.empty_like(T); rate=np.empty_like(T)
    pressure=np.empty((nt,op.nz)); velocity=np.empty((nt,op.nz+1)); uz=np.empty((nt,op.nz+1,op.nr)); ur=np.empty((nt,op.nz,op.nr+1)); plocal=np.empty_like(T); pin_r=np.empty((nt,op.nr))
    pin=np.empty(nt); fout=np.empty(nt); inventory=np.empty(nt); reacted=np.empty(nt)
    mass_defect=np.empty(nt); energy_defect=np.empty(nt); wall=np.empty(nt); eos=np.empty(nt)
    area=np.pi*op.radial_denominator; vol=area*op.dz
    weights=area/area.sum()
    mw=op.flow.masses
    for j in range(nt):
        c=C[j]; t=T[j]
        dc,dt=op.terms(c,t)
        eta[j]=op.last_eta; phi[j]=op.last_phi; rate[j]=op.last_rate_mol_m3_s
        snap=op.last_flow_snapshot
        local_p=RGAS*t*c.sum(axis=0)
        eos[j]=np.max(abs(local_p-snap.axial_pressure_Pa[:,None])/snap.axial_pressure_Pa[:,None])
        pressure[j]=snap.axial_pressure_Pa; velocity[j]=snap.face_velocity_m_s@weights; uz[j]=snap.face_velocity_m_s; ur[j]=snap.radial_face_velocity_m_s; plocal[j]=snap.cell_pressure_Pa; pin_r[j]=snap.inlet_pressure_by_r_Pa; pin[j]=snap.inlet_pressure_Pa
        adv,dax,rad=op._transport_fluxes(c,snap.face_velocity_m_s); flux=adv+dax
        fout[j]=np.sum(area*flux[0,-1])
        inventory[j]=op.eps*np.sum(vol*C[j,0])
        reacted[j]=(1-op.eps)*np.sum(vol*rate[j])
        # Independent telescoping mass check with molecular weights.
        mass_storage=op.eps*np.sum(vol*dc*mw[:,None,None])
        net_mass=np.sum(area*mw[:,None]*(flux[:,0]-flux[:,-1]))
        mass_defect[j]=mass_storage-net_mass
        dU, hf = energy_fluxes(op, t, dc, dt, snap.face_velocity_m_s, adv, dax)
        wall[j]=np.sum(vol*op.last_energy_terms['wall_W_m3'])
        # zero conductive boundary flux at both ends in fixed-molar-flow mode
        energy_defect[j]=np.sum(vol*dU)-(np.sum(area*(hf[0]-hf[-1]))+wall[j])
    fin=op.flow.nominal_molar_flow_mol_s*op.flow.xin[0]
    history={'time_s':times,'T_max_K':T.max(axis=(1,2)),'T_mean_K':(T@weights).mean(axis=1),
             'T_outlet_area_mean_K':T[:,-1]@weights,'CO2_boundary_deficit':1-fout/fin,
             'CO2_reaction_rate_over_feed':reacted/fin,'CO2_inventory_mol':inventory,
             'CO2_outlet_mol_s':fout,'eta_min':eta.min(axis=(1,2)),'eta_max':eta.max(axis=(1,2)),
             'inlet_pressure_bar':pin/1e5,'wall_heat_into_bed_W':wall,
             'max_radial_pressure_deviation_relative':eos,'mass_balance_residual_kg_s':mass_defect,'energy_balance_residual_W':energy_defect}
    arrays={'time_s':times,'z_m':op.z,'r_m':op.r,'r_edges_m':op.r_edges,'T_K':T,'C_mol_m3':C,'eta':eta,'phi_R':phi,
            'rate_mol_m3cat_s':rate,'pressure_Pa':pressure,'velocity_faces_m_s':velocity,'axial_velocity_faces_m_s':uz,'radial_velocity_faces_m_s':ur,'local_pressure_Pa':plocal,'inlet_pressure_by_r_Pa':pin_r,**history}
    zz,rr=np.meshgrid(op.z,op.r,indexing='ij')
    final={'z_m':zz.ravel(),'r_m':rr.ravel(),'T_K':T[-1].ravel(),
           'eta':eta[-1].ravel(),'phi_R':phi[-1].ravel(),
           'rate_mol_m3cat_s':rate[-1].ravel(),
           'local_pressure_bar':plocal[-1].ravel(),
           'axial_velocity_cell_m_s':(.5*(uz[-1,:-1]+uz[-1,1:])).ravel(),
           'radial_velocity_cell_m_s':(.5*(ur[-1,:,:-1]+ur[-1,:,1:])).ravel()}
    for i,name in enumerate(model.species_order): final['C_'+name+'_mol_m3']=C[-1,i].ravel()
    axial={'z_m':op.z,'T_area_mean_K':T[-1]@weights,'T_axis_cell_K':T[-1,:,0],
           'T_wall_cell_K':T[-1,:,-1],'pressure_bar':pressure[-1]/1e5}
    return arrays, {'History':history,'Final field':final,'Axial profiles':axial}
