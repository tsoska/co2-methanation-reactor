from __future__ import annotations

from dataclasses import dataclass


def resolve_solver_family(solver_type: str) -> str:
    return solver_type[5:] if solver_type.startswith("cinf_") else solver_type


def resolve_solver_type_for_algorithm_mode(solver_type: str, algorithm_mode: str) -> str:
    solver_family = resolve_solver_family(solver_type)
    normalized_mode = algorithm_mode.strip().lower()
    if normalized_mode == "cinf":
        return f"cinf_{solver_family}"
    if normalized_mode == "normal":
        return solver_family
    raise ValueError(f"Unknown 2D algorithm mode '{algorithm_mode}'. Must be 'cinf' or 'normal'.")


@dataclass(frozen=True)
class RequestedOutputSet:
    requested_outputs: frozenset[str]
    write_all_outputs: bool

    @classmethod
    def from_names(cls, requested_outputs: tuple[str, ...]) -> "RequestedOutputSet":
        normalized = frozenset(str(name).strip().lower() for name in requested_outputs)
        return cls(requested_outputs=normalized, write_all_outputs="all" in normalized)

    def includes(self, name: str) -> bool:
        return self.write_all_outputs or name.lower() in self.requested_outputs


__all__ = [
    "RequestedOutputSet",
    "resolve_solver_family",
    "resolve_solver_type_for_algorithm_mode",
]
