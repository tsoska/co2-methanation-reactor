"""Run 1D/2D cases with matched axial transport closures and coefficients."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='reference')
    parser.add_argument('--dimension', choices=['1d', '2d', 'both'], default='both')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--overwrite', action='store_true', help='Replace existing case output')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'configs/comparison_1d_2d/manifest.json').read_text())
    cases = manifest['cases'] if args.case == 'all' else [c for c in manifest['cases'] if c['name'] == args.case]
    if not cases:
        parser.error('Unknown case; choose all or ' + ', '.join(c['name'] for c in manifest['cases']))
    from src.workflows import pseudohomogeneous_1d as one, pseudohomogeneous_2d as two
    axial = {key: manifest[key] for key in ('axial_species_diffusivity_m2_s', 'axial_thermal_conductivity_W_m_K')}
    metadata = {**axial, 'axial_dispersion_model': 'scaled',
                'axial_thermal_conductivity_model': 'scaled',
                'local_gas_properties': True,
                'axial_transport_disabled': all(value == 0 for value in axial.values())}
    for case in cases:
        for dim in (['1d', '2d'] if args.dimension == 'both' else [args.dimension]):
            cfg = json.loads((ROOT/case[dim]).read_text())
            out = ROOT/cfg['output']['directory']
            cfg['transport'] = {**cfg.get('transport', {}), **axial}
            cfg['axial_dispersion_model'] = 'scaled'
            cfg['axial_thermal_conductivity_model'] = 'scaled'
            if args.smoke:
                cfg['reactor']['Nz'] = 8
                if dim == '2d':
                    cfg['reactor']['Nr'] = 4
                cfg['time'].update(t_end_s=.1, outputs=3)
                out = ROOT/'results/comparison_1d_2d_smoke'/case['name']/dim
            if (out/(cfg['output']['basename']+'.npz')).exists() and not args.overwrite:
                raise FileExistsError(f'Existing output: {out}. Use --overwrite only to replace it.')
            print('Running', case['name'], dim, flush=True)
            (one if dim == '1d' else two).run(cfg, plots=not args.no_plots, output_dir=out)
            (out/'comparison_transport.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
