from __future__ import annotations


class TransientSolverNotImplemented(RuntimeError):
    pass


def require_transient_solver():
    raise TransientSolverNotImplemented(
        "The current reactor workflow is steady axial marching, not transient time integration."
    )


__all__ = ["TransientSolverNotImplemented", "require_transient_solver"]
