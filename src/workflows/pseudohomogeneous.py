"""Select a pseudo-homogeneous workflow from a case configuration."""
from . import pseudohomogeneous_1d, pseudohomogeneous_2d
from .pseudohomogeneous_common import load_input

WORKFLOWS = {
    '1d': pseudohomogeneous_1d,
    '2d': pseudohomogeneous_2d,
}
MODEL_NAMES = {dim: f'pseudohomogeneous_{dim}_integral_thiele' for dim in WORKFLOWS}


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def resolve(source, dimension=None):
    case = load_input(source)
    if 'dimension' in case:
        configured_dimension = case.pop('dimension')
        selected = dimension or configured_dimension
        profiles = case.pop('profiles')
        if selected not in WORKFLOWS or selected not in profiles:
            raise ValueError(f'Missing or unsupported dimension profile: {selected}')
        _merge(case, profiles[selected])
        case['model'] = MODEL_NAMES[selected]
    else:
        selected = next((key for key, name in MODEL_NAMES.items()
                         if name == case.get('model')), None)
        if selected is None or dimension not in (None, selected):
            raise ValueError('Model and requested dimension must match for a single-model config')
    return WORKFLOWS[selected], case


def build(config, *, dimension=None):
    workflow, case = resolve(config, dimension)
    return workflow.build(case)


def run(config, *, dimension=None, restart=None, **options):
    workflow, case = resolve(config, dimension)
    if restart is not None:
        if workflow is not pseudohomogeneous_1d:
            raise ValueError('Restart requires the 1D model')
        options['restart'] = restart
    return workflow.run(case, **options)
