"""Plots for the single-temperature integral-Thiele models."""
import numpy as np


def plot_1d(prefix, history):
    times, T = history["time_s"], history["T_K"]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        2, 2,
        figsize=(10, 7),
        layout='constrained'
    )

    # Temperature history
    ax[0, 0].plot(
        times,
        history['T_max_K'] - 273.15,
        label='Maximum'
    )
    ax[0, 0].plot(
        times,
        T[:, -1] - 273.15,
        label='Outlet cell'
    )
    ax[0, 0].legend()
    ax[0, 0].set(
        xlabel='Time (s)',
        ylabel='Temperature (°C)'
    )

    # Temperature profiles at selected times
    snapshot_times = [0, 10, 20, 30, 40, 100]

    snapshot_indices = np.unique([
        int(np.argmin(np.abs(times - t)))
        for t in snapshot_times
        if times[0] <= t <= times[-1]
    ])

    for j in snapshot_indices:
        ax[0, 1].plot(
            history['z_m'],
            T[j] - 273.15,
            label=f'{times[j]:.3g} s'
        )

    ax[0, 1].legend()
    ax[0, 1].set(
        xlabel='z (m)',
        ylabel='Temperature (°C)'
    )

    # CO2 conversion indicators
    ax[1, 0].plot(
        times,
        history['CO2_boundary_deficit'],
        label='Boundary deficit'
    )
    ax[1, 0].plot(
        times,
        history['CO2_reaction_rate_over_feed'],
        label='Reaction / feed'
    )
    ax[1, 0].legend()
    ax[1, 0].set(
        xlabel='Time (s)',
        ylabel='CO2 fraction'
    )

    # Final effectiveness factor
    ax[1, 1].plot(history['z_m'], history['eta'][-1])
    ax[1, 1].set(
        xlabel='z (m)',
        ylabel='Final effectiveness factor'
    )

    for a in ax.flat:
        a.grid(alpha=0.25)

    fig.savefig(str(prefix) + '.png', dpi=150)
    plt.close(fig)


def plot_2d(prefix,a,weights):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    z,r,t=a['z_m'],a['r_m'],a['time_s']
    for axis,field,label in [(ax[0,0],a['T_K'][-1]-273.15,'Final temperature (°C)'),
                             (ax[0,1],a['eta'][-1],'Final effectiveness factor')]:
        z_edges=np.linspace(0,z[-1]+(z[1]-z[0])/2,len(z)+1)
        mesh=axis.pcolormesh(z_edges,a['r_edges_m']*1000,field.T,shading='flat')
        fig.colorbar(mesh,ax=axis,label=label)
        axis.set(xlabel='z (m)',ylabel='r (mm)')
    ax[1,0].plot(t,a['T_max_K']-273.15,label='Maximum')
    ax[1,0].plot(t,a['T_outlet_area_mean_K']-273.15,label='Outlet area mean')
    ax[1,0].set(xlabel='Time (s)',ylabel='Temperature (°C)')
    ax[1,1].plot(t,a['CO2_boundary_deficit'],label='Boundary deficit')
    ax[1,1].plot(t,a['CO2_reaction_rate_over_feed'],label='Reaction / feed')
    ax[1,1].set(xlabel='Time (s)',ylabel='CO2 fraction')
    for axis in ax[1]: axis.legend();axis.grid(alpha=.25)
    fig.savefig(str(prefix)+'.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for k,label in [(0,'Axis cell'),(-1,'Wall cell')]:
        ax[0].plot(z,a['T_K'][-1,:,k]-273.15,label=label)
    ax[0].plot(z,a['T_K'][-1]@weights-273.15,label='Area mean')
    hot=int(np.argmax(a['T_K'][-1].max(axis=1)))
    for k in sorted(set([0,hot,len(z)-1])):
        ax[1].plot(r*1000,a['T_K'][-1,k]-273.15,label=f'z={z[k]:.4g} m')
    ax[0].set(xlabel='z (m)',ylabel='Final temperature (°C)')
    ax[1].set(xlabel='r (mm)',ylabel='Final temperature (°C)')
    for axis in ax: axis.legend();axis.grid(alpha=.25)
    fig.savefig(str(prefix)+'_profiles.png',dpi=150);plt.close(fig)

    if 'local_pressure_Pa' in a:
        fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for k,label in [(0,'Axis cell'),(-1,'Wall cell')]:
            ax[0].plot(z,a['local_pressure_Pa'][-1,:,k]/1e5,label=label)
        ax[0].set(xlabel='z (m)',ylabel='Final local pressure (bar)')
        ax[0].legend();ax[0].grid(alpha=.25)
        ax[1].plot(t,100*a['max_radial_pressure_deviation_relative'])
        ax[1].set(xlabel='Time (s)',ylabel='Max radial pressure deviation (%)')
        ax[1].grid(alpha=.25)
        fig.savefig(str(prefix)+'_pressure.png',dpi=150);plt.close(fig)
