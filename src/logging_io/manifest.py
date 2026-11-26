from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResultPaths:
    root: Path

    @property
    def workflow_name(self) -> str:
        return self.root.parent.name.replace("-", "_")

    def _name(self, stem: str, suffix: str) -> str:
        return f"{self.workflow_name}_{stem}{suffix}"

    @property
    def logs(self) -> Path:
        return self.root / "data" / "logs"

    @property
    def metadata(self) -> Path:
        return self.root / "metadata"

    @property
    def two_d_axial_cinf_csv(self) -> Path:
        return self.root / "data" / "2-d" / "axial_profiles" / "cinf" / self._name("two_d_axial_profiles_cinf", ".csv")

    @property
    def two_d_axial_hard_csv(self) -> Path:
        return self.two_d_axial_normal_csv

    @property
    def two_d_axial_normal_csv(self) -> Path:
        return self.root / "data" / "2-d" / "axial_profiles" / "normal" / self._name("two_d_axial_profiles_normal", ".csv")

    @property
    def two_d_fields_png(self) -> Path:
        return self.root / "data" / "2-d" / "fields" / self._name("two_d_fields", ".png")

    @property
    def two_d_cinf_vs_hard_png(self) -> Path:
        return self.two_d_cinf_vs_normal_png

    @property
    def two_d_cinf_vs_normal_png(self) -> Path:
        return self.root / "data" / "comparison" / "cinf_vs_normal" / self._name("two_d_axial_profiles_cinf_vs_normal", ".png")

    @property
    def one_d_axial_csv(self) -> Path:
        return self.root / "data" / "1-d" / "axial_profiles" / self._name("one_d_axial_profiles", ".csv")

    @property
    def one_d_summary_png(self) -> Path:
        return self.root / "data" / "1-d" / "axial_profiles" / self._name("one_d_summary_profiles", ".png")

    @property
    def one_d_species_png(self) -> Path:
        return self.root / "data" / "1-d" / "species_profiles" / self._name("one_d_species_reaction_profiles", ".png")

    @property
    def two_d_vs_one_d_png(self) -> Path:
        return self.root / "data" / "comparison" / "full_2d_vs_full_1d" / self._name("two_d_vs_one_d_profiles", ".png")

    @property
    def two_d_diagnostics_csv(self) -> Path:
        return self.root / "data" / "2-d" / "diagnostics" / self._name("two_d_layer_diagnostics", ".csv")

    @property
    def two_d_fully_coupled_residual_csv(self) -> Path:
        return self.root / "data" / "2-d" / "diagnostics" / self._name("two_d_fully_coupled_residual_history", ".csv")

    @property
    def two_d_fully_coupled_residual_plot(self) -> Path:
        return self.root / "data" / "2-d" / "diagnostics" / self._name("two_d_fully_coupled_residual_history", ".png")

    @property
    def two_d_validation_axial_centerline_csv(self) -> Path:
        return self.root / "data" / "2-d" / "validation" / self._name("two_d_validation_axial_centerline_profiles", ".csv")

    @property
    def two_d_validation_radial_peak_csv(self) -> Path:
        return self.root / "data" / "2-d" / "validation" / self._name("two_d_validation_radial_profile_at_peak_temperature", ".csv")

    @property
    def two_d_validation_radial_outlet_csv(self) -> Path:
        return self.root / "data" / "2-d" / "validation" / self._name("two_d_validation_radial_profile_at_outlet", ".csv")

    @property
    def two_d_condition_plot(self) -> Path:
        return self.root / "data" / "2-d" / "diagnostics" / self._name("two_d_condition_numbers", ".png")

    @property
    def metadata_json(self) -> Path:
        return self.metadata / "metadata.json"

    @property
    def run_log(self) -> Path:
        return self.logs / "run_methanation.log"

    @property
    def workflow_event_log_jsonl(self) -> Path:
        return self.logs / "workflow_events.jsonl"

    @property
    def workflow_summary_json(self) -> Path:
        return self.logs / "workflow_summary.json"

    def ensure_directories(self):
        for path in [
            self.logs,
            self.metadata,
        ]:
            path.mkdir(parents=True, exist_ok=True)


__all__ = ["ResultPaths"]
