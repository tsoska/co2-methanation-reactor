"""Entry point for transient 1D and axisymmetric 2D CO2 methanation research."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest='command',required=True)
    simulate=cmd.add_parser('simulate',help='Run a single 2D heterogeneous transient simulation')
    simulate.add_argument('--config',default='configs/baseline.json')
    simulate.add_argument('--no-plots',action='store_true')
    simulate.add_argument('--no-report',action='store_true',help='Skip automatic postprocessing')
    simulate.add_argument('--kinetic-samples',type=int,default=9,help='Number of stored times to re-evaluate pellet kinetics (default: 9)')
    study=cmd.add_parser('study',help='Run spatial, pellet or BDF convergence comparisons')
    study.add_argument('--config',default='configs/grid_study.json')
    study.add_argument('--no-plots',action='store_true')
    study.add_argument('--dry-run',action='store_true',help='Validate/show study cases without solving BDF')
    analysis=cmd.add_parser('analyze',help='Offline field profiles, grid projection, and wall-flux analyses')
    analysis.add_argument('kind',choices=['profiles','radial','axial','wall'])
    analysis.add_argument('--input',help='One NPZ file for profiles')
    analysis.add_argument('--inputs',nargs='+',help='Saved convergence NPZ files')
    analysis.add_argument('--nr',type=int,default=12)
    analysis.add_argument('--output-dir',default='results/analysis')
    analysis.add_argument('--no-plots',action='store_true')
    report=cmd.add_parser('report',help='Offline report from consolidated simulate NPZ+JSON (no new BDF run)')
    report.add_argument('--input',required=True,help='Saved simulation NPZ')
    report.add_argument('--json',help='Metadata JSON; defaults to same filename stem')
    report.add_argument('--output-dir',help='Report directory (default: simulation folder/report)')
    report.add_argument('--kinetic-samples',type=int,default=9,help='Re-evaluate pellet kinetics at N saved times; 0 disables')
    report.add_argument('--audit-samples',type=int,default=3,help='Independent energy audits at N times; 0 disables')
    report.add_argument('--no-plots',action='store_true')
    repair=cmd.add_parser('repair-history',help='Correct saved volume means and regenerate history files (no new BDF run)')
    repair.add_argument('--input',required=True,help='Previously saved simulation .npz file')
    repair.add_argument('--no-excel',action='store_true',help='Skip Excel output')
    repair.add_argument('--no-plots',action='store_true',help='Skip updating original history PNG')
    verify=cmd.add_parser('verify',help='Execute automated regression/verification suite')
    verify.add_argument('--pattern',default='test_*.py')
    for name in ('simulate-1d', 'study-1d'):
        sub=cmd.add_parser(name,help='Pseudo-homogeneous 1D transient with approximate pellet effectiveness')
        sub.add_argument('--config',default='configs/pseudohomogeneous_1d.json' if name=='simulate-1d' else 'configs/axial_1d.json')
        sub.add_argument('--no-plots',action='store_true')
        if name == 'simulate-1d':
            sub.add_argument('--restart',help='Previous 1D NPZ: restore final T and all concentrations')
            sub.add_argument('--output-dir',help='Override output directory')
            sub.add_argument('--coolant-K',type=float,help='Override coolant temperature in Kelvin')
    two=cmd.add_parser('simulate-2d',help='Pseudo-homogeneous axisymmetric 2D with integral-Thiele effectiveness')
    two.add_argument('--config',default='configs/koschany_2d.json')
    two.add_argument('--no-plots',action='store_true')
    two.add_argument('--output-dir')
    two.add_argument('--coolant-K',type=float)
    args=parser.parse_args(argv)
    if args.command == 'simulate-2d':
        from src.workflows.pseudohomogeneous_2d import run
        run(args.config,plots=not args.no_plots,output_dir=args.output_dir,coolant_K=args.coolant_K)
        return

    if args.command in ('simulate-1d','study-1d'):
        from src.workflows.pseudohomogeneous_1d import run, study
        if args.command == 'simulate-1d':
            run(args.config,plots=not args.no_plots,restart=args.restart,
                output_dir=args.output_dir,coolant_K=args.coolant_K)
        else:
            study(args.config,plots=not args.no_plots)
        return
    if args.command=='simulate':
        from src.workflows.transient_simulation import run_simulation
        run_simulation(args.config,with_plots=not args.no_plots,
                       make_report=not args.no_report, kinetic_samples=args.kinetic_samples)
    elif args.command=='report':
        from src.postprocessing.transient_report import create_report
        create_report(args.input,json_path=args.json,output_dir=args.output_dir,
                      plots=not args.no_plots,kinetic_samples=args.kinetic_samples,
                      audit_samples=args.audit_samples)
    elif args.command=='repair-history':
        from src.postprocessing.repair_simulation_history import repair_saved_history
        repair_saved_history(args.input, excel=not args.no_excel, plots=not args.no_plots)
    elif args.command=='study':
        import json
        conf=json.loads(Path(args.config).read_text(encoding='utf8'))
        if 'base_config' in conf:
            from src.workflows.configured_convergence import prepare_study, run_configured_study
            if args.dry_run:
                prepared = prepare_study(args.config)
                print('Base:', prepared['base_path'])
                print('Parameter:', prepared['spec']['study']['parameter'])
                print('Physical settings: inherited unchanged from base configuration')
                if prepared.get('reuse_npz') is not None:
                    print('Verified saved-solution reuse:', prepared['reuse_npz'])
                    print('BDF will be skipped for the matching grid; completed'
                          ' other cases can resume from output/cases/')
                for i, (value, case) in enumerate(zip(prepared['spec']['study']['values'], prepared['cases'])):
                    print(f'  case_{i:03d}: {value}, Nz={case["reactor"]["Nz"]}, '
                          f'Nr={case["reactor"]["Nr"]}, shells={case["pellet"]["shells"]}, '
                          f'Tcool={case["cooling"]["temperature_K"]} K, '
                          f't_end={case["time"]["t_end_s"]} s')
            else:
                run_configured_study(args.config, plots=not args.no_plots)
        else:
            if args.dry_run:
                parser.error('--dry-run requires a new-style study with base_config')
            # Historical convergence format remains readable for reproducibility.
            from src.workflows.convergence_study import run_stage10i
            allowed={'reactor_grids','pellet_shells','tolerance_factors','studies','film',
                     'inlet_flow_mode','t_end','outputs','rtol','atol','max_step',
                     'outlet_pressure_bar','output_dir','radial_stretch_power'}
            unexpected=set(conf)-allowed
            if unexpected:
                parser.error(f'Unknown legacy study config keys: {sorted(unexpected)}')
            run_stage10i(**conf,plots=not args.no_plots)
    elif args.command=='analyze':
        if args.kind=='profiles':
            if not args.input:
                parser.error('profiles requires --input FILE.npz')
            from verification.field_profiles import analyze_stage10i
            analyze_stage10i(input_npz=args.input,output_dir=args.output_dir,
                             plots=not args.no_plots)
        else:
            if not args.inputs:
                parser.error(f'{args.kind} requires --inputs FILE.npz [...]')
            if args.kind=='radial':
                from verification.radial_restriction import run_stage10m
                run_stage10m(inputs=args.inputs,output_dir=args.output_dir,plots=not args.no_plots)
            elif args.kind=='axial':
                from verification.axial_restriction import run_stage10o
                run_stage10o(inputs=args.inputs,nr=args.nr,
                             output_dir=args.output_dir,plots=not args.no_plots)
            else:
                from verification.wall_heat_loss import run_stage10n
                run_stage10n(inputs=args.inputs,output_dir=args.output_dir,plots=not args.no_plots)
    else:
        raise SystemExit(subprocess.call([sys.executable,'-m','unittest','discover','-s','tests',
                                         '-p',args.pattern,'-v']))


if __name__=='__main__':
    main()
