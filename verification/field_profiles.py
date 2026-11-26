"""compare Stage 10I final-state fields on common physical coordinates.

Post-processing ONLY: it reuses existing Stage 10I .npz and .json files and
never calls the reactor solver.

PowerShell example (from the methanation_reactor directory):
  uv run python -m verification.legacy.run_transient_stage10j --input "results/axial/stage10i_film_fixed_molar_flow_t0p1s.npz" --output-dir "results/axial_profiles"
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


FIELD_DEFINITIONS = {
    "Ts": ("Ts_final_K", "Solid temperature", "K"),
    "CO2": ("C_CO2_final_mol_m3", "CO2 concentration", "mol/m³"),
}


def _fractions(value: str | tuple[float, ...]) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in value.split(",")) if isinstance(value, str) else tuple(float(item) for item in value)
    except ValueError as exc:
        raise ValueError("Fractions must be comma-separated numbers, e.g. 0.25,0.5,0.75") from exc
    if not 1 <= len(values) <= 6 or any(not np.isfinite(x) or not 0 < x < 1 for x in values):
        raise ValueError("Provide 1..6 fractions strictly between 0 and 1")
    return values


def _uniform_centers(centers: np.ndarray, *, name: str) -> float:
    """Validate a cell-centred uniform grid beginning at the physical origin."""
    if centers.ndim != 1 or centers.size < 2 or not np.all(np.isfinite(centers)):
        raise ValueError(f"{name}: expected at least two finite 1D cell centres")
    extent = 2.0 * centers.size * centers[0]
    expected = (np.arange(centers.size) + 0.5) * extent / centers.size
    if extent <= 0 or not np.allclose(centers, expected, rtol=1e-9, atol=1e-12):
        raise ValueError(f"{name}: not a uniform, origin-centred finite-volume grid")
    return float(extent)


def interpolate_axis(centers: np.ndarray, values: np.ndarray,
                     targets: np.ndarray, *, axis: int) -> np.ndarray:
    """Piecewise-linear values on cell centres, linear extrapolation at edges.

    The extrapolation is diagnostic ONLY: it does not impose a physical wall BC.
    """
    centers = np.asarray(centers, dtype=float)
    targets = np.atleast_1d(np.asarray(targets, dtype=float))
    if centers.ndim != 1 or centers.size < 2 or targets.ndim != 1:
        raise ValueError("Expected 1D arrays; need at least two cell centres")
    data = np.moveaxis(np.asarray(values, dtype=float), axis, 0)
    if data.shape[0] != len(centers) or np.any(np.diff(centers) <= 0):
        raise ValueError("Centre coordinates and field shape do not match")
    upper = np.clip(np.searchsorted(centers, targets, side="right"), 1, len(centers) - 1)
    lower = upper - 1
    fraction = (targets - centers[lower]) / (centers[upper] - centers[lower])
    fraction = fraction.reshape((len(targets),) + (1,) * (data.ndim - 1))
    interpolated = data[lower] * (1.0 - fraction) + data[upper] * fraction
    return np.moveaxis(interpolated, 0, axis)


def reconstruct_field(case: dict, field: str, z_points: np.ndarray,
                      r_points: np.ndarray) -> np.ndarray:
    """Bilinear reconstruction sampled on the common tensor-product point grid."""
    along_z = interpolate_axis(case["z_m"], case["fields"][field], z_points, axis=0)
    return interpolate_axis(case["r_m"], along_z, r_points, axis=1)


def cylindrical_reconstructed_norms(case: dict, reference: dict, field: str,
                                   *, samples: int = 121) -> dict[str, float]:
    """Volume-weighted difference to finest tested case (NOT continuum error)."""
    if samples < 8:
        raise ValueError("At least 8 reconstruction samples per coordinate required")
    if not np.allclose(case["geometry"], reference["geometry"], rtol=1e-9, atol=1e-12):
        raise ValueError("Cannot compare different physical reactor geometries")
    length, radius = case["geometry"]
    z_edges = np.linspace(0.0, length, samples + 1)
    r_edges = np.linspace(0.0, radius, samples + 1)
    z_points = (z_edges[1:] + z_edges[:-1]) / 2
    r_points = (r_edges[1:] + r_edges[:-1]) / 2
    delta = reconstruct_field(case, field, z_points, r_points) - reconstruct_field(reference, field, z_points, r_points)
    annulus = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    volumes = (np.diff(z_edges))[:, None] * annulus[None, :]
    volume = float(np.sum(volumes))
    return {
        "L1": float(np.sum(volumes * np.abs(delta)) / volume),
        "L2": float(np.sqrt(np.sum(volumes * delta**2) / volume)),
        "Linf": float(np.max(np.abs(delta))),
    }


def _load_cases(npz_path: Path, json_path: Path, *, study: str):
    if not npz_path.is_file():
        raise FileNotFoundError(f"Stage 10I NPZ not found: {npz_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Matching Stage 10I JSON not found: {json_path}")
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    if metadata.get("model") != "stage10i_numerical_convergence":
        raise ValueError("JSON is not a Stage 10I numerical convergence report")
    info = metadata.get("studies", {}).get(study)
    if not info or len(info.get("levels", [])) < 2:
        raise ValueError(f"Stage 10I report needs at least 2 levels for study '{study}'")
    cases = []
    with np.load(npz_path, allow_pickle=False) as saved:
        for level in info["levels"]:
            case_id = level["case_id"]
            required = (f"{case_id}_z_m", f"{case_id}_r_m",
                        *(f"{case_id}_{key}" for key, _, _ in FIELD_DEFINITIONS.values()))
            missing = [key for key in required if key not in saved]
            if missing:
                raise ValueError(f"Missing Stage 10I NPZ arrays: {', '.join(missing)}")
            z_m, r_m = (np.asarray(saved[required[0]], dtype=float),
                        np.asarray(saved[required[1]], dtype=float))
            fields = {field: np.asarray(saved[f"{case_id}_{definition[0]}"], dtype=float)
                      for field, definition in FIELD_DEFINITIONS.items()}
            for key, array in fields.items():
                if array.shape != (len(z_m), len(r_m)) or not np.all(np.isfinite(array)):
                    raise ValueError(f"Invalid {key} array shape/values in {case_id}")
            geometry = (_uniform_centers(z_m, name=f"{case_id}.z"),
                        None)
            face_key = f"{case_id}_r_edges_m"
            if face_key in saved:
                radial_edges = np.asarray(saved[face_key], dtype=float)
                if (radial_edges.shape != (len(r_m)+1,)
                        or np.any(np.diff(radial_edges) <= 0)
                        or not np.all(np.isfinite(radial_edges))
                        or not np.isclose(radial_edges[0], 0., rtol=0, atol=1e-12)
                        or not np.allclose(r_m, (radial_edges[1:]+radial_edges[:-1])/2,
                                           rtol=1e-9, atol=1e-12)):
                    raise ValueError(f"{case_id}: inconsistent graded radial FV faces")
                geometry = (geometry[0], float(radial_edges[-1]))
            else:
                # Stage 10I data generated before Stage 10L had uniform Nr cells.
                radius = _uniform_centers(r_m, name=f"{case_id}.r")
                radial_edges = np.linspace(0., radius, len(r_m)+1)
                geometry = (geometry[0], radius)
            case = {"label": level["label"], "case_id": case_id,
                    "level": level, "z_m": z_m, "r_m": r_m,
                    "r_edges_m": radial_edges, "fields": fields, "geometry": geometry}
            if cases and not np.allclose(cases[0]["geometry"], geometry,
                                         rtol=1e-9, atol=1e-12):
                raise ValueError("Stage 10I cases use different physical geometries")
            cases.append(case)
    if cases[-1]["case_id"] != info["reference_case_id"]:
        raise ValueError("Stage 10I reference case is not the last tested level")
    return metadata, cases


def _plot_profiles(cases: list[dict], *, field: str, coordinate: str,
                   fractions: tuple[float, ...], output_path: Path, t_end_s: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, title, units = FIELD_DEFINITIONS[field]
    fig, axes = plt.subplots(1, len(fractions), figsize=(5.0 * len(fractions), 4.2),
                             squeeze=False, constrained_layout=True)
    for axis, fraction in zip(axes[0], fractions):
        for case in cases:
            length, radius = case["geometry"]
            if coordinate == "radial":
                # Fix z/L and overlay values over r/R, including sampled cell centres.
                fixed_z = np.array([fraction * length])
                line_positions = np.linspace(0.0, radius, 201)
                line_values = reconstruct_field(case, field, fixed_z, line_positions)[0]
                markers = reconstruct_field(case, field, fixed_z, case["r_m"])[0]
                horizontal, marker_x = line_positions / radius, case["r_m"] / radius
                subtitle, xlabel = f"z/L = {fraction:g}", "r/R"
            else:
                # Fix r/R and overlay values over z/L, including sampled cell centres.
                fixed_r = np.array([fraction * radius])
                line_positions = np.linspace(0.0, length, 201)
                line_values = reconstruct_field(case, field, line_positions, fixed_r)[:, 0]
                markers = reconstruct_field(case, field, case["z_m"], fixed_r)[:, 0]
                horizontal, marker_x = line_positions / length, case["z_m"] / length
                subtitle, xlabel = f"r/R = {fraction:g}", "z/L"
            line, = axis.plot(horizontal, line_values, lw=1.5, label=case["label"])
            axis.plot(marker_x, markers, "o", color=line.get_color(), ms=3)
        axis.set(title=subtitle, xlabel=xlabel, ylabel=f"{title} ({units})", xlim=(0, 1))
        axis.grid(alpha=0.25)
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.legend(title="Grid", fontsize=8)
    fig.suptitle(f"Stage 10J | {title}: {coordinate} profiles | t={t_end_s:g} s")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def analyze_stage10i(*, input_npz: str | Path, output_dir: str | Path = "results/stage10j",
                     study: str = "reactor", radial_z_fractions: str = "0.25,0.5,0.75",
                     axial_r_fractions: str = "0.25,0.5,0.75",
                     samples: int = 121, plots: bool = True) -> dict:
    input_npz = Path(input_npz)
    metadata, cases = _load_cases(input_npz, input_npz.with_suffix(".json"), study=study)
    z_fractions, r_fractions = _fractions(radial_z_fractions), _fractions(axial_r_fractions)
    if not 8 <= samples <= 1001:
        raise ValueError("--samples must be between 8 and 1001")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = cases[-1]
    rows = []
    for case in cases:
        diff = case["level"].get("difference_to_finest")
        row = {"level": case["label"], "case_id": case["case_id"],
               "Nz": len(case["z_m"]), "Nr": len(case["r_m"]),
               "reference_case_id": reference["case_id"]}
        for field in FIELD_DEFINITIONS:
            original_name = "Ts_K" if field == "Ts" else "C_CO2_mol_m3"
            old = (diff["field_volume_weighted_norms"][original_name]
                   if diff is not None else {key: 0. for key in
                                             ("L1", "L2", "Linf", "L1_final", "L2_final", "Linf_final")})
            new = cylindrical_reconstructed_norms(case, reference, field, samples=samples)
            for norm in ("L1", "L2", "Linf"):
                row[f"{field}_FV_step_peak_over_time_{norm}"] = float(old[norm])
                row[f"{field}_FV_step_final_{norm}"] = float(old[f"{norm}_final"])
                row[f"{field}_reconstructed_final_{norm}"] = new[norm]
        rows.append(row)

    csv_path = output_dir / f"reactor_profiles_{study}_norms.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plots = []
    for field in FIELD_DEFINITIONS if plots else ():
        for coordinate, fractions in (("radial", z_fractions), ("axial", r_fractions)):
            path = output_dir / f"reactor_profiles_{study}_{field}_{coordinate}.png"
            _plot_profiles(cases, field=field, coordinate=coordinate,
                           fractions=fractions, output_path=path,
                           t_end_s=float(metadata["t_end_s"]))
            plots.append(str(path))

    report = {
        "source_npz": str(input_npz), "source_json": str(input_npz.with_suffix(".json")),
        "study": study, "reference_case_id": reference["case_id"],
        "physical_time_s": float(metadata["t_end_s"]),
        "reactor_length_m": cases[0]["geometry"][0],
        "reactor_radius_m": cases[0]["geometry"][1],
        "common_grid_samples_per_axis": samples,
        "radial_profile_at_z_over_L": z_fractions,
        "axial_profile_at_r_over_R": r_fractions,
        "comparisons": rows, "plots": plots,
        "interpretation": (
            "Distances to finest TESTED grid, not continuum/exact errors. "
            "FV_step_peak_over_time norms from 10I are the largest norm among "
            "the saved physical times, whereas FV_step_final and reconstructed_final "
            "refer strictly to the last time. FV_step_final uses piecewise-constant "
            "cell values; reconstructed_final compares bilinear cell-centre "
            "interpolants on a fixed common grid, weighted by cylindrical volume. "
            "Profile endpoints use linear extrapolation outside first/last cell "
            "centres: no physical boundary condition is imposed or recovered. "
            "This diagnostic never changes the reactor physics or solver."
        ),
    }
    json_path = output_dir / f"reactor_profiles_{study}_summary.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding="utf-8")
    print(f"Saved: {csv_path}, {json_path}")
    print("Plots:", *plots, sep="\n  ")
    print("Reconstruction is a diagnostic, NOT an independently validated exact solution.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to saved Stage 10I .npz file")
    parser.add_argument("--output-dir", default="results/stage10j")
    parser.add_argument("--study", default="reactor", choices=["reactor", "pellet", "time"])
    parser.add_argument("--radial-z-fractions", default="0.25,0.5,0.75",
                        help="Fixed z/L locations for radial profiles")
    parser.add_argument("--axial-r-fractions", default="0.25,0.5,0.75",
                        help="Fixed r/R locations for axial profiles")
    parser.add_argument("--samples", type=int, default=121,
                        help="Common integration-grid cells per physical coordinate")
    args = parser.parse_args()
    analyze_stage10i(input_npz=args.input, output_dir=args.output_dir,
                     study=args.study, radial_z_fractions=args.radial_z_fractions,
                     axial_r_fractions=args.axial_r_fractions, samples=args.samples)


if __name__ == "__main__":
    main()
