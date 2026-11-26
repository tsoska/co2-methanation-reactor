"""
Fixed-topology C-infinity solver alternatives for the 2-D reactor model.

These solvers are intentionally separate from ``reactor_2d.solvers``.  The
production solvers keep adaptive SciPy integration/root-finding, while this
package replaces adaptive control flow with static unrolls, smooth gates,
soft integer candidate mixtures, and fixed regularized Newton updates.
"""
from .method_of_lines import solve_cinf_method_of_lines
from .coupled_layer import solve_cinf_coupled_layer
from .fully_coupled import solve_cinf_fully_coupled

solve_method_of_lines = solve_cinf_method_of_lines
solve_coupled_layer = solve_cinf_coupled_layer
solve_fully_coupled = solve_cinf_fully_coupled

__all__ = [
    "solve_cinf_method_of_lines",
    "solve_cinf_coupled_layer",
    "solve_cinf_fully_coupled",
    "solve_method_of_lines",
    "solve_coupled_layer",
    "solve_fully_coupled",
]
