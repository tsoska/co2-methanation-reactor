from __future__ import annotations

from settings import RUN_WORKFLOW_CONFIG, RUN_WORKFLOW_CONFIG_ZHANG2020
from settings.run_selection import ACTIVE_RUN_TARGET, AVAILABLE_RUN_TARGETS, RUN_TARGET_OPTIONS

from .cinf_vs_normal_methods_comparison import run_cinf_vs_normal_methods_comparison_workflow
from .normal_methods_comparison import run_normal_methods_comparison_workflow
from .workflow import run_reactor_workflow


RUN_TARGET_DESCRIPTIONS: dict[str, str] = {
    "default": "Main default reactor workflow from `settings/conditions/default_conditions.py`.",
    "zhang2020": "Zhang2020 scenario workflow from `settings/conditions/zhang2020_conditions.py`.",
    "normal_methods_comparison": "Configured multi-method 2-D solver comparison workflow.",
    "cinf_vs_normal_methods_comparison": "C∞ vs normal code-path comparison across all configured 2-D solver cases.",
}


def list_run_targets() -> dict[str, str]:
    return {name: RUN_TARGET_DESCRIPTIONS.get(name, "") for name in AVAILABLE_RUN_TARGETS}


def run_named_target(target_name: str, *, options: dict[str, object] | None = None, dry_run: bool = False):
    if target_name not in AVAILABLE_RUN_TARGETS:
        valid = ", ".join(AVAILABLE_RUN_TARGETS)
        raise ValueError(f"Unknown run target '{target_name}'. Valid targets: {valid}")

    resolved_options = dict(RUN_TARGET_OPTIONS.get(target_name, {}))
    if options:
        resolved_options.update(options)

    if dry_run:
        print(f"Selected run target: {target_name}")
        print(f"Description: {RUN_TARGET_DESCRIPTIONS.get(target_name, '')}")
        print(f"Options: {resolved_options}")
        return {"target": target_name, "dry_run": True, "options": resolved_options}

    if target_name == "default":
        return run_reactor_workflow(RUN_WORKFLOW_CONFIG, workflow_name=target_name)
    if target_name == "zhang2020":
        return run_reactor_workflow(RUN_WORKFLOW_CONFIG_ZHANG2020, workflow_name=target_name)
    if target_name == "normal_methods_comparison":
        return run_normal_methods_comparison_workflow()
    if target_name == "cinf_vs_normal_methods_comparison":
        return run_cinf_vs_normal_methods_comparison_workflow()

    raise RuntimeError(f"Unhandled run target: {target_name}")


def run_active_target(*, dry_run: bool = False):
    return run_named_target(ACTIVE_RUN_TARGET, dry_run=dry_run)


__all__ = ["list_run_targets", "run_named_target", "run_active_target"]
