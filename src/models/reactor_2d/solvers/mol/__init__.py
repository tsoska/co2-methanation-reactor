"""
mol package — Method-of-Lines solver sub-package.

Public API
----------
    solve_method_of_lines   main entry point (solver.py)

Internal modules
----------------
    _state.py          MolState dataclass, pack/unpack helpers (Y_i basis)
    _reporter.py       MolProgressReporter (reusable live progress table)
    _rhs.py            build_rhs() -- RHS closure factory
    _integrate.py      run_ivp() / run_rk4() integration backends
    _conservation.py   check_conservation() -- post-solve mass & energy balance
    solver.py          solve_method_of_lines() minimal orchestrator
"""
from .solver import solve_method_of_lines
from ._reporter import MolProgressReporter, MolProgressRow
from ._state import MolState
from ._conservation import check_conservation

__all__ = [
    "solve_method_of_lines",
    "MolProgressReporter",
    "MolProgressRow",
    "MolState",
    "check_conservation",
]
