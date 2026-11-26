from .experiment_inputs import *
from .run_1d_case import *
from .run_2d_case import *
from .run_comparison import *
from .run_experiment import *
from ..workflows.workflow import *
from ..workflows.workflow_config import *


"""Main runner package namespace.

The consolidated top-level executable entry point is `run_project.py` (with
`run.bat` as a thin Windows wrapper). Reusable reactor model code lives under
`src.models`, chemistry under `src.chemistry`, numerics under `src.numerics`,
plotting under `src.plotting`, and structured logging/IO dataclasses under
`src.logging_io`.
"""
