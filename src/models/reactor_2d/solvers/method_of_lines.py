"""Compatibility shim: implementation lives in mol/ sub-package."""
from .mol import solve_method_of_lines  # noqa: F401

__all__ = ["solve_method_of_lines"]

