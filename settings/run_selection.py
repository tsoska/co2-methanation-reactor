from __future__ import annotations

AVAILABLE_RUN_TARGETS: tuple[str, ...] = (
    "default",
    "zhang2020",
    "normal_methods_comparison",
    "cinf_vs_normal_methods_comparison",
)

# Edit only this line for the normal day-to-day workflow.
ACTIVE_RUN_TARGET: str = "default"

# Optional per-target settings used by the unified launcher.
RUN_TARGET_OPTIONS: dict[str, dict[str, object]] = {
    "default": {},
    "zhang2020": {},
    "normal_methods_comparison": {},
    "cinf_vs_normal_methods_comparison": {},
}


__all__ = ["AVAILABLE_RUN_TARGETS", "ACTIVE_RUN_TARGET", "RUN_TARGET_OPTIONS"]