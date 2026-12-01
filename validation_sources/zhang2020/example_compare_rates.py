"""Example comparison of the Zhang 2020 reaction-rate models.

Run from this folder:

    python example_compare_rates.py

It writes rate_comparison_example.csv for a dry 4:1 H2:CO2 feed using the
canonical implementation in reference_data/kinetics/reaction_rate_models.py.
"""

import csv
from pathlib import Path
import sys

KINETICS_DIR = Path(__file__).resolve().parent / "reference_data" / "kinetics"
sys.path.insert(0, str(KINETICS_DIR))

from reaction_rate_models import (
    zhang_model_a,
    zhang_model_b,
    zhang_model_c,
)


def main() -> None:
    total_pressure_mpa = 0.6
    y_h2 = 0.80
    y_co2 = 0.20
    p_h2 = total_pressure_mpa * y_h2
    p_co2 = total_pressure_mpa * y_co2
    rows = []
    for T in [523.15, 548.15, 573.15, 598.15, 623.15, 648.15, 673.15]:
        rate_a_raw = zhang_model_a(T, p_h2, p_co2, apply_author_factor=False)
        rate_a_scaled = zhang_model_a(T, p_h2, p_co2, apply_author_factor=True)
        rate_b = zhang_model_b(T, p_h2, p_co2)
        rate_c_raw_h = zhang_model_c(T, p_co2, apply_author_factor=False)
        rate_c_scaled_h = zhang_model_c(T, p_co2, apply_author_factor=True)
        rows.append(
            {
                "T_K": T,
                "zhang_model_a_raw_mol_gcat_s": float(rate_a_raw),
                "zhang_model_a_scaled_mol_gcat_s": float(rate_a_scaled),
                "zhang_model_b_mol_gcat_s": float(rate_b),
                "zhang_model_c_raw_mol_gcat_h": float(rate_c_raw_h),
                "zhang_model_c_scaled_mol_gcat_h": float(rate_c_scaled_h),
            }
        )

    out = Path(__file__).with_name("rate_comparison_example.csv")
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
