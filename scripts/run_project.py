"""Project CLI, invoked via the root run_project.py or python -m scripts.run_project."""
import argparse

from src.workflows import pseudohomogeneous as reactor
from src.workflows.configured_convergence import prepare_study, run_configured_study
from src.workflows.pseudohomogeneous_1d import study
from src.workflows.transient_simulation import run_simulation


def main(argv=None):
    parser = argparse.ArgumentParser(description='Packed-bed reactor simulations and studies')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('reactor', 'simulate-1d', 'simulate-2d', 'study-1d', 'simulate', 'study'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--config', required=True)
        cmd.add_argument('--no-plots', action='store_true')
        if name in ('reactor', 'simulate-1d', 'simulate-2d'):
            cmd.add_argument('--output-dir')
            cmd.add_argument('--coolant-K', type=float)
            if name != 'simulate-2d':
                cmd.add_argument('--restart')
        if name == 'reactor':
            cmd.add_argument('--dimension', choices=reactor.WORKFLOWS)
        if name == 'study':
            cmd.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    plots = not args.no_plots
    if args.command == 'study-1d':
        return study(args.config, plots=plots)
    if args.command == 'study':
        if args.dry_run:
            print(prepare_study(args.config))
            return
        return run_configured_study(args.config, plots=plots)
    if args.command == 'simulate':
        return run_simulation(args.config, with_plots=plots)
    dimension = args.dimension if args.command == 'reactor' else args.command[-2:]
    return reactor.run(args.config, dimension=dimension, plots=plots,
                       output_dir=args.output_dir, coolant_K=args.coolant_K,
                       restart=getattr(args, 'restart', None))


if __name__ == '__main__':
    main()
