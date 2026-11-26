"""
2-D reactor solver package.

Three solvers are provided, selectable via FullChemistry2DConfig.solver_type:

    "method_of_lines"  ->  solve_method_of_lines   (method_of_lines.py)
    "coupled_layer"    ->  solve_coupled_layer      (coupled_layer.py)
    "fully_coupled"    ->  solve_fully_coupled      (fully_coupled.py)

Shared utilities (state packing, transport helpers, nonlinearity monitors,
diagnostics builder) live in _shared.py and are imported by all three.
"""
from .method_of_lines import solve_method_of_lines
from .coupled_layer import solve_coupled_layer
from .fully_coupled import solve_fully_coupled

__all__ = [
    "solve_method_of_lines",
    "solve_coupled_layer",
    "solve_fully_coupled",
]
