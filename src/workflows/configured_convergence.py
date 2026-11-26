"""Convergence studies driven by the *same validated JSON* as ``simulate``.

Each level is a fresh model obtained from ``options_from_config``; only one
resolution parameter changes.  The saved finest level is a numerical surrogate,
not a certified continuum solution or experimental validation.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.models.reactor_2d.solvers.transient.grid_error_metrics import endpoint_reactor_metrics
from src.postprocessing.excel_export import write_numeric_workbook
from src.numerics.grids.radial_grid import RadialGrid
from src.workflows.convergence_study import _compare, _save_plots
from src.workflows.reactor_factory import build_reactor, options_from_config
from src.workflows.transient_simulation import _run, read_config


_ALLOWED = {
    'reactor.Nz': ('reactor', 'Nz', 'reactor'),
    'reactor.Nr': ('reactor', 'Nr', 'reactor'),
    'pellet.shells': ('pellet', 'shells', 'pellet'),
    'time.tolerance_factor': ('time', None, 'time'),
}


def _find_base_path(study_path: Path, name: str) -> Path:
    """Support paths relative to the study file and the working directory.

    ``baseline.json`` next to the study file is preferred; the explicit
    ``configs/baseline.json`` form used in older instructions also works.
    """
    candidate = Path(name)
    choices = ([candidate] if candidate.is_absolute() else
               [study_path.parent / candidate, Path.cwd() / candidate])
    for path in choices:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f'Base configuration {name!r} not found; checked: '
                            + ', '.join(str(p) for p in choices))


def _same_run_config(requested, stored):
    """Only output paths may differ. No tolerance-based physics matching."""
    if not isinstance(stored, dict):
        return False
    try:
        normalized = read_config(stored)
    except (ValueError, TypeError, KeyError):
        return False
    return {k: v for k, v in requested.items() if k != 'output'} == {
        k: v for k, v in normalized.items() if k != 'output'}


def _read_run_metadata(npz_path):
    json_path = npz_path.with_suffix('.json')
    if not json_path.is_file():
        raise FileNotFoundError(f'Reusing {npz_path} requires its original '
                                f'companion metadata JSON: {json_path}. '
                                'Restore the original JSON or remove reuse_simulation '
                                'from the study JSON to recompute this case.')
    try:
        info = json.loads(json_path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f'Invalid saved run metadata: {json_path}') from exc
    if (not isinstance(info, dict) or
            info.get('model') != 'transient_2d_heterogeneous_co2_methanation' or
            not isinstance(info.get('configuration'), dict)):
        raise ValueError(f'{json_path} is not compatible simulate metadata')
    return info


def _load_stored_fields(npz_path, config):
    """Read a full simulate history; validate FV mesh and physical output times."""
    geom, time, pellet = config['reactor'], config['time'], config['pellet']
    nz, nr, nt = geom['Nz'], geom['Nr'], time['outputs']
    required = ['time_s', 'z_m', 'r_m', 'r_edges_m',
                'Tg_history_K', 'Ts_history_K']
    names = ('CO2', 'H2', 'CH4', 'H2O', 'N2')
    required += [f'C_{n}_history_mol_m3' for n in names]
    with np.load(npz_path, allow_pickle=False) as data:
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f'Cannot reuse {npz_path}: missing arrays {missing}')
        arrays = {key: np.asarray(data[key], dtype=float).copy() for key in required}
    for key, shape in [('Tg_history_K',(nt,nz,nr)),
                       ('Ts_history_K',(nt,nz,nr)),
                       *[(f'C_{n}_history_mol_m3',(nt,nz,nr)) for n in names]]:
        if arrays[key].shape != shape:
            raise ValueError(f'Cannot reuse {npz_path}: {key} has shape '
                             f'{arrays[key].shape}, expected {shape}')
    for name, size in [('time_s',nt),('z_m',nz),('r_m',nr),('r_edges_m',nr+1)]:
        if arrays[name].shape != (size,):
            raise ValueError(f'Cannot reuse {npz_path}: wrong {name} length')
    if any(not np.isfinite(arr).all() for arr in arrays.values()):
        raise ValueError(f'Cannot reuse {npz_path}: NaN/inf in stored fields')
    if not np.allclose(arrays['time_s'], np.linspace(0,time['t_end_s'],nt),atol=1e-10,rtol=1e-10):
        raise ValueError('Stored output times do not match requested output times')
    z_expected = (np.arange(nz)+0.5)*geom['length_m']/nz
    if not np.allclose(arrays['z_m'], z_expected,atol=1e-12,rtol=1e-12):
        raise ValueError('Stored axial positions do not match the requested grid')
    # Verify *true* nonuniform cylindrical mesh and its cell centers.
    g = RadialGrid.wall_stretched(nr,geom['diameter_m']/2,geom['radial_stretch_power'])
    for key, expected in [('r_edges_m',g.edges),('r_m',g.cell_centers)]:
        if not np.allclose(arrays[key],expected,atol=1e-12,rtol=1e-12):
            raise ValueError(f'Stored {key} does not match the requested radial mesh')
    return SimpleNamespace(
        t_s=arrays['time_s'],z_m=arrays['z_m'],r_m=arrays['r_m'],
        temperature_K=arrays['Tg_history_K'],solid_temperature_K=arrays['Ts_history_K'],
        concentration_mol_m3={name:arrays[f'C_{name}_history_mol_m3'] for name in names})


def _load_case(npz_path, config):
    metadata = _read_run_metadata(npz_path)
    if not _same_run_config(config, metadata['configuration']):
        raise ValueError(f'Stored simulation {npz_path} uses different physics or numerical settings')
    result = _load_stored_fields(npz_path, config)
    result.nfev = int(metadata.get('solver',{}).get('nfev',0))
    model = build_reactor(**options_from_config(config))
    return model, result, metadata


def prepare_study(study_path):
    """Validate a study fully before starting any expensive BDF run."""
    path = Path(study_path)
    spec = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(spec, dict) or
            not {'base_config', 'study', 'output'} <= set(spec) or
            set(spec) - {'base_config', 'study', 'output', 'reuse_simulation'}):
        raise ValueError('Study JSON needs base_config, study, output; optional reuse_simulation')
    if 'reuse_simulation' in spec and (not isinstance(spec['reuse_simulation'], str)
                                        or not spec['reuse_simulation'].strip()):
        raise ValueError('reuse_simulation must be a nonempty NPZ path')
    if not isinstance(spec['base_config'], str) or not spec['base_config'].strip():
        raise ValueError('base_config must be a nonempty path')
    if not isinstance(spec['study'], dict) or set(spec['study']) != {'parameter', 'values'}:
        raise ValueError('study must have exactly parameter and values')
    if not isinstance(spec['output'], dict) or set(spec['output']) != {'directory', 'basename'}:
        raise ValueError('output must have exactly directory and basename')
    if (not isinstance(spec['output']['directory'], str)
            or not spec['output']['directory'].strip()):
        raise ValueError('output.directory must be a nonempty path')
    basename = spec['output']['basename']
    if (not isinstance(basename, str) or not basename
            or not basename.replace('_', '').replace('-', '').isalnum()):
        raise ValueError('output.basename must use only letters, digits, _ or -')
    parameter = spec['study']['parameter']
    if parameter not in _ALLOWED:
        raise ValueError(f'Unsupported study.parameter {parameter!r}; choose from {list(_ALLOWED)}')
    values = spec['study']['values']
    if not isinstance(values, list) or len(values) < 2:
        raise ValueError('study.values must contain at least two increasing resolutions')
    if parameter == 'time.tolerance_factor':
        if (any(type(x) not in (int, float) or not np.isfinite(x) or x <= 0 or x > 1
                for x in values) or any(b >= a for a, b in zip(values, values[1:]))):
            raise ValueError('time.tolerance_factor values must decrease, e.g. [1,0.3,0.1]')
    else:
        low, high = (2, 64) if parameter.startswith('reactor.') else (2, 40)
        if (any(type(x) is not int or x < low or x > high for x in values)
                or any(b <= a for a, b in zip(values, values[1:]))):
            raise ValueError(f'{parameter}: strictly increasing integers in [{low},{high}] required')
    base_path = _find_base_path(path, spec['base_config'])
    baseline = read_config(base_path)
    cases = []
    section, field, study_group = _ALLOWED[parameter]
    for value in values:
        cfg = deepcopy(baseline)
        if parameter == 'time.tolerance_factor':
            cfg['time']['rtol'] = baseline['time']['rtol'] * float(value)
            cfg['time']['atol'] = baseline['time']['atol'] * float(value)
        else:
            cfg[section][field] = value
        # Reuse precisely the same numerical/physical validation as simulate.
        # read_config supports dictionaries and normalizes any legacy omissions.
        cfg = read_config(cfg)
        cases.append(cfg)
    reuse = None
    if 'reuse_simulation' in spec:
        reuse = _find_base_path(path, spec['reuse_simulation'])
        if reuse.suffix.lower() != '.npz':
            raise ValueError('reuse_simulation must point to a .npz file')
        # Reject missing metadata and non-matching physical cases *before* any BDF run.
        reference = _read_run_metadata(reuse)
        matching = [i for i, cfg in enumerate(cases)
                    if _same_run_config(cfg, reference['configuration'])]
        if len(matching) != 1:
            raise ValueError('Existing simulation configuration does not match exactly one '
                             'study level. Do not reuse a different physical case.')
        _load_stored_fields(reuse, cases[matching[0]])  # field/mesh/time integrity check
    return {'spec': spec, 'base_path': base_path, 'base': baseline,
            'cases': cases, 'group': study_group, 'reuse_npz': reuse}


def _write_case_checkpoint(path, config, result, metrics, *, elapsed):
    """Persist each expensive 5-second BDF run before attempting the next grid.

    Same NPZ/JSON schema as one normal transient simulate run; this allows
    standard physical + mesh matching on resume. This is a *completed* run,
    not an integrator checkpoint inside a single BDF time integration.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        'model': 'transient_2d_heterogeneous_co2_methanation',
        'configuration': config,
        'solver': {'method': 'BDF', 'nfev': int(result.nfev),
                   'wall_seconds': float(elapsed)},
        'endpoint': metrics,
        'saved_by': 'configured_convergence_per_case_checkpoint',
    }
    arrays = dict(
        time_s=result.t_s, z_m=result.z_m, r_m=result.r_m,
        r_edges_m=RadialGrid.wall_stretched(
            config['reactor']['Nr'],config['reactor']['diameter_m']/2,
            config['reactor']['radial_stretch_power']).edges,
        Tg_history_K=result.temperature_K, Ts_history_K=result.solid_temperature_K,
    )
    for species, values in result.concentration_mol_m3.items():
        arrays[f'C_{species}_history_mol_m3'] = values
    temp_npz = path.with_suffix('.npz.tmp')
    temp_json = path.with_suffix('.json.tmp')
    with temp_npz.open('wb') as dest:
        np.savez_compressed(dest, **arrays)
    temp_json.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False),
                         encoding='utf-8')
    temp_npz.replace(path)
    temp_json.replace(path.with_suffix('.json'))


def _reuse_checkpoint_if_any(path, config):
    if not path.exists() and not path.with_suffix('.json').exists():
        return None
    # A stray orphan checkpoint indicates an interrupted write. Avoid silently
    # using a half-finished run or overwriting user data.
    if not path.is_file() or not path.with_suffix('.json').is_file():
        raise ValueError(f'Incomplete saved case checkpoint at {path}. '
                         'Move it away and rerun this case.')
    model, result, metadata = _load_case(path, config)
    if metadata.get('saved_by') != 'configured_convergence_per_case_checkpoint':
        raise ValueError(f'Unexpected checkpoint metadata for {path}')
    return model, result


def _flatten_config(cfg):
    for section, params in cfg.items():
        if section == 'output':
            continue  # not a physical/numerical setting
        for key, value in params.items():
            if isinstance(value, dict):
                for child, scalar in value.items():
                    yield f'{section}.{key}.{child}', scalar
            else:
                yield f'{section}.{key}', value


def _study_table(levels, runs, parameter):
    columns = {
        'parameter': [], 'value': [], 'case_id': [],
        'Nz': [], 'Nr': [], 'pellet_shells': [],
        'rtol': [], 'atol': [], 'wall_seconds': [], 'BDF_nfev': [],
        'source': [],
        'Ts_max_K': [], 'Tg_max_K': [], 'rate_max_mol_m3cat_s': [],
        'CO2_boundary_deficit': [],
        'species_budget_defect_mol_s': [], 'energy_budget_defect_W': [],
        'abs_dTs_max_to_next_K': [], 'abs_dTs_max_to_finest_K': [],
        'Ts_field_L2_to_next_K': [], 'Ts_field_L2_to_finest_K': [],
        'CO2_field_L2_to_next_mol_m3': [], 'CO2_field_L2_to_finest_mol_m3': [],
    }
    for level in levels:
        run = runs[level['case_id']]
        endpoint = level['endpoint']
        next_ = level['difference_to_next_finer']
        finest = level['difference_to_finest']
        row = dict(
            parameter=parameter, value=level['value'], case_id=level['case_id'],
            Nz=run['Nz'], Nr=run['Nr'], pellet_shells=run['pellet_shells'],
            rtol=run['rtol'], atol=run['atol'], wall_seconds=run['wall_seconds'],
            BDF_nfev=run['BDF_nfev'], source=run['source'], Ts_max_K=endpoint['Ts_max_K'],
            Tg_max_K=endpoint['Tg_max_K'], rate_max_mol_m3cat_s=endpoint['rate_max_mol_m3cat_s'],
            CO2_boundary_deficit=endpoint['CO2_fvm_boundary_deficit'],
            species_budget_defect_mol_s=endpoint['species_budget_max_defect_mol_s'],
            energy_budget_defect_W=endpoint['energy_budget_defect_W'],
            abs_dTs_max_to_next_K=(None if next_ is None else next_['endpoint']['Ts_max_K']['abs']),
            abs_dTs_max_to_finest_K=(None if finest is None else finest['endpoint']['Ts_max_K']['abs']),
            Ts_field_L2_to_next_K=(None if next_ is None else next_['field_volume_weighted_norms']['Ts_K']['L2']),
            Ts_field_L2_to_finest_K=(None if finest is None else finest['field_volume_weighted_norms']['Ts_K']['L2']),
            CO2_field_L2_to_next_mol_m3=(None if next_ is None else next_['field_volume_weighted_norms']['C_CO2_mol_m3']['L2']),
            CO2_field_L2_to_finest_mol_m3=(None if finest is None else finest['field_volume_weighted_norms']['C_CO2_mol_m3']['L2']),
        )
        for key in columns:
            columns[key].append(row[key])
    return columns


def run_configured_study(study_path, *, plots=True):
    """Run the study; emit machine-readable metadata, FV fields and native Excel."""
    prep = prepare_study(study_path)
    spec, base = prep['spec'], prep['base']
    parameter = spec['study']['parameter']
    values = spec['study']['values']
    group = prep['group']
    # Case checkpoints survive a later failure/interruption: expensive completed
    # levels are automatically reused on the next study invocation.
    target = Path(spec['output']['directory'])
    case_dir = target / 'cases'
    case_records = []
    runs = {}
    arrays = {}
    for i, (value, cfg) in enumerate(zip(values, prep['cases'])):
        case_id = f'case_{i:03d}'
        r, p, t = cfg['reactor'], cfg['pellet'], cfg['time']
        print(f'[{case_id}] {parameter}={value:g}, reactor={r["Nz"]}x{r["Nr"]}, '
              f'pellet={p["shells"]}, Tcool={cfg["cooling"]["temperature_K"]:g} K, '
              f't_end={t["t_end_s"]:g} s', flush=True)
        reused_path = prep['reuse_npz']
        use_existing = False
        if reused_path is not None:
            existing_meta = _read_run_metadata(reused_path)
            use_existing = _same_run_config(cfg, existing_meta['configuration'])
        checkpoint = case_dir / f'{case_id}.npz'
        if use_existing:
            print(f'[{case_id}] Reusing saved solution: {reused_path} '
                  '(no BDF rerun)', flush=True)
            model, result, old_info = _load_case(reused_path, cfg)
            source = 'reused_saved_simulation'
            elapsed = 0.0  # time spent in the *present* study
        else:
            saved = _reuse_checkpoint_if_any(checkpoint, cfg)
            if saved is not None:
                print(f'[{case_id}] Resuming from completed case checkpoint: '
                      f'{checkpoint}', flush=True)
                model, result = saved
                source = 'reused_checkpoint'
                elapsed = 0.0
            else:
                model, result, elapsed = _run(**options_from_config(cfg))
                source = 'new_BDF_run'
        metrics = endpoint_reactor_metrics(model, result)
        if source == 'new_BDF_run':
            _write_case_checkpoint(checkpoint, cfg, result, metrics, elapsed=elapsed)
            print(f'[{case_id}] checkpoint saved: {checkpoint}', flush=True)
        record = {'model': model, 'result': result, 'metrics': metrics}
        case_records.append(record)
        runs[case_id] = {
            'Nz': r['Nz'], 'Nr': r['Nr'], 'pellet_shells': p['shells'],
            'rtol': t['rtol'], 'atol': t['atol'],
            'wall_seconds': float(elapsed), 'BDF_nfev': int(result.nfev),
            'source': source,
            'reused_npz': str(reused_path) if use_existing else None,
            'endpoint': metrics, 'configuration': cfg,
        }
        arrays.update({
            f'{case_id}_time_s': result.t_s,
            f'{case_id}_z_m': result.z_m,
            f'{case_id}_r_m': result.r_m,
            f'{case_id}_r_edges_m': model.radial_grid.edges,
            f'{case_id}_Tg_max_K': np.max(result.temperature_K, axis=(1, 2)),
            f'{case_id}_Ts_max_K': np.max(result.solid_temperature_K, axis=(1, 2)),
            f'{case_id}_Tg_final_K': result.temperature_K[-1],
            f'{case_id}_Ts_final_K': result.solid_temperature_K[-1],
        })
        for species in model.species_order:
            arrays[f'{case_id}_C_{species}_final_mol_m3'] = result.concentration_mol_m3[species][-1]
        print(f'[{case_id}] completed in {elapsed:.2f} s, '
              f'Ts_max={metrics["Ts_max_K"]:.5f} K', flush=True)
    levels = []
    for index, (value, case) in enumerate(zip(values, case_records)):
        levels.append({
            'label': str(value), 'value': value, 'case_id': f'case_{index:03d}',
            'endpoint': case['metrics'],
            'difference_to_finest': (_compare(case, case_records[-1]) if index < len(values)-1 else None),
            'difference_to_next_finer': (_compare(case, case_records[index+1]) if index < len(values)-1 else None),
        })
    groups = {group: {
        'parameter': parameter, 'reference_case_id': f'case_{len(values)-1:03d}',
        'reference_interpretation': 'Finest *tested* level; NOT exact continuum truth',
        'levels': levels,
    }}
    summary = {
        # Retain Stage10I on-disk schema so existing offline axial/radial/wall
        # verification tools can read exactly the same named NPZ arrays.
        'model': 'stage10i_numerical_convergence',
        'workflow': 'configured_convergence_v1',
        'base_config_source': str(prep['base_path']),
        'base_configuration': base,
        'variation': {'parameter': parameter, 'values': values},
        'reuse_simulation': (str(prep['reuse_npz']) if prep['reuse_npz'] else None),
        'inlet_flow_mode': base['boundary']['inlet_flow_mode'],
        'radial_stretch_power': base['reactor']['radial_stretch_power'],
        'film': base['pellet']['film_mass_transfer'],
        't_end_s': base['time']['t_end_s'],
        'outputs': base['time']['outputs'],
        'max_step_s': base['time']['max_step_s'],
        'outlet_pressure_bar_override': base['boundary']['outlet_pressure_bar'],
        'baseline_case_id': f'case_{values.index(base[_ALLOWED[parameter][0]][_ALLOWED[parameter][1]]):03d}'
            if _ALLOWED[parameter][1] is not None and base[_ALLOWED[parameter][0]][_ALLOWED[parameter][1]] in values
            else None,
        'studies': groups,
        'runs': runs,
        'interpretation': ('Only the selected study parameter varies. Full physical settings '
                           'are copied from base_configuration. The finest *tested* level '
                           'is a surrogate numerical reference; all field norms are '
                           'finite-volume, axisymmetric volume-weighted comparisons.'),
        'resume_note': ('Completed study cases are checkpointed under output/cases and '
                        'automatically reused when configuration exactly matches. '
                        'These are per-case saved histories, not partial-BDF restart files.'),
        'limitations': ('This does not validate reaction kinetics or establish an exact '
                        'continuum error. Saved output times are not internal BDF steps. '
                        'For spatial convergence, verify that pellet and temporal errors '
                        'are smaller than spatial errors before drawing conclusions.'),
    }
    target = Path(spec['output']['directory'])
    target.mkdir(parents=True, exist_ok=True)
    stem = target / spec['output']['basename']
    Path(f'{stem}.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                            allow_nan=False), encoding='utf-8')
    np.savez_compressed(str(stem)+'.npz', **arrays)
    config_rows = list(_flatten_config(base))
    workbook = write_numeric_workbook(
        str(stem)+'.xlsx',
        {
            'Convergence': _study_table(levels, runs, parameter),
            'Base Configuration': {
                'parameter': [r[0] for r in config_rows],
                'value': [r[1] for r in config_rows],
            },
        },
    )
    pictures = _save_plots(stem, groups) if plots else []
    print('Saved:', f'{stem}.json', f'{stem}.npz', str(workbook), *pictures,
          sep='\n  ', flush=True)
    return summary
