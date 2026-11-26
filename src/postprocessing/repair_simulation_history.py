"""Rebuild consolidated simulation mean-temperature traces from saved FVM fields.

This is an offline, reversible *output correction*: it never runs the BDF solver,
changes chemistry, or modifies any other saved physical-state arrays.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np


def _temperature_means(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    tg = np.asarray(data['Tg_history_K'], dtype=float)
    ts = np.asarray(data['Ts_history_K'], dtype=float)
    edges = np.asarray(data['r_edges_m'], dtype=float)
    if tg.ndim != 3 or ts.shape != tg.shape:
        raise ValueError('Expected matching (time,z,r) gas/solid temperature fields')
    nt, nz, nr = tg.shape
    if edges.shape != (nr + 1,) or not np.all(np.diff(edges) > 0):
        raise ValueError('Missing or invalid radial FV edges')
    if not np.isclose(edges[0], 0, rtol=0, atol=1e-12):
        raise ValueError('Expected axisymmetric grid starting at r=0')
    if not (np.all(np.isfinite(tg)) and np.all(np.isfinite(ts))):
        raise ValueError('Nonfinite temperature field')
    # For equal-length axial FV cells the constant axial multiplier cancels.
    # Broadcast annular areas to all axial FV cells before summing denominator.
    area = np.pi * np.diff(edges**2)
    volume_weights = np.broadcast_to(area[None, :], (nz, nr))
    denominator = float(volume_weights.sum())
    return (
        np.sum(tg * volume_weights[None, :, :], axis=(1, 2)) / denominator,
        np.sum(ts * volume_weights[None, :, :], axis=(1, 2)) / denominator,
    )


def _backup_once(path: Path) -> None:
    if path.exists():
        backup = path.with_name(path.name + '.before_mean_fix.bak')
        if not backup.exists():
            shutil.copy2(path, backup)


def _write_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    fd, temp = tempfile.mkstemp(suffix='.npz', prefix='.mean_fix_', dir=path.parent)
    os.close(fd)
    try:
        np.savez_compressed(temp, **arrays)
        # Ensure a usable archive exists before replacing the old output.
        with np.load(temp, allow_pickle=False) as check:
            assert set(check.files) == set(arrays)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _history_keys(arrays: dict[str, np.ndarray]) -> list[str]:
    """One-dimensional traces suitable for the unique native Excel history."""
    time=np.asarray(arrays['time_s'])
    keys=[key for key,value in arrays.items() if np.asarray(value).ndim == 1
          and np.asarray(value).shape == time.shape
          and key not in {'z_m','r_m','r_edges_m'}]
    return ['time_s']+[key for key in keys if key != 'time_s']


def _write_xlsx(path: Path, arrays: dict[str, np.ndarray], keys: list[str]) -> bool:
    from src.postprocessing.excel_export import write_numeric_workbook
    write_numeric_workbook(path, {'Simulation History': {key: arrays[key] for key in keys}})
    return True


def _write_history_plot(path: Path, arrays: dict[str, np.ndarray]) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    t = arrays['time_s']
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    axes[0].plot(t, arrays['Ts_max_K']-273.15, label='Solid max')
    axes[0].plot(t, arrays['Tg_max_K']-273.15, label='Gas max')
    axes[0].plot(t, arrays['Ts_mean_K']-273.15, '--', label='Solid volume mean')
    axes[0].plot(t, arrays['Tg_mean_K']-273.15, '--', label='Gas volume mean')
    axes[0].set(ylabel='Temperature (°C)', title='Transient reactor temperature')
    axes[0].legend()
    axes[1].plot(t, arrays['CO2_inventory_mol'], label='CO2 inventory')
    axes[1].set(xlabel='Physical time (s)', ylabel='CO2 inventory (mol)',
                title='Transient CO2 storage')
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def repair_saved_history(npz_path: str | Path, *, excel: bool = True, plots: bool = True) -> dict[str, Path | bool]:
    """Correct mean traces in existing NPZ, regenerate optional XLSX and PNG.

    The NPZ original is backed up once. All underlying temperature and
    species fields remain unchanged. Does not require the simulation JSON.
    """
    path = Path(npz_path)
    if not path.is_file() or path.suffix.lower() != '.npz':
        raise ValueError(f'Expected existing simulation .npz: {path}')
    with np.load(path, allow_pickle=False) as npz:
        arrays = {key: npz[key] for key in npz.files}
    required = {'time_s', 'Tg_history_K', 'Ts_history_K', 'r_edges_m',
                'Tg_mean_K', 'Ts_mean_K'}
    missing = required.difference(arrays)
    if missing:
        raise ValueError(f'Not a consolidated simulation NPZ; missing {sorted(missing)}')
    tg_mean, ts_mean = _temperature_means(arrays)
    arrays['Tg_mean_K'] = tg_mean
    arrays['Ts_mean_K'] = ts_mean
    _backup_once(path)
    _write_npz_atomic(path, arrays)
    keys = _history_keys(arrays)
    xlsx_path = path.with_name(path.stem + '_history.xlsx')
    has_xlsx = _write_xlsx(xlsx_path, arrays, keys) if excel else False
    # Older releases saved a second CSV representation: move it aside safely.
    from src.postprocessing.excel_export import archive_old_csv_files
    archive_old_csv_files(path.parent,[path.stem+'_history.csv'])
    png_path = path.with_name(path.stem + '_history.png')
    if plots and {'Ts_max_K', 'Tg_max_K', 'CO2_inventory_mol'} <= arrays.keys():
        _backup_once(png_path)
        _write_history_plot(png_path, arrays)
    print(f'Corrected volume-weighted mean temperatures using {arrays["Tg_history_K"].shape[1]} axial FV cells.')
    print(f'First saved time: Tg_mean={tg_mean[0]:.6f} K, Ts_mean={ts_mean[0]:.6f} K')
    print('Updated NPZ:', path)
    if has_xlsx:
        print('Excel:', xlsx_path)
    if plots:
        print('History figure:', png_path)
    return {'npz': path, 'xlsx': xlsx_path if has_xlsx else False}
