"""Run the 430 K reference with Edwards–Richardson axial dispersion."""
from src.workflows.pseudohomogeneous_1d import read_config, run


if __name__ == '__main__':
    config = read_config('configs/reference_430K.json')
    config['axial_dispersion_model'] = 'edwards_richardson'
    run(config, output_dir='results/specchia_edwards')
