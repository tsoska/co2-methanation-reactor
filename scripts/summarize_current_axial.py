"""Compare each simplified run to the full model on the same mesh."""
import csv
from pathlib import Path
import numpy as np

folder = Path("results/current_axial")
with (folder/"summary.csv").open() as src:
    rows = list(csv.DictReader(src))
with (folder/"differences.csv").open("w", newline="") as out:
    for i, row in enumerate(rows):
        nz = row["Nz"]
        ref = next(r for r in rows if r["case"] == "both" and r["Nz"] == nz)
        with np.load(folder/f"both_{nz}.npz") as full, np.load(folder/f"{row['case']}_{nz}.npz") as trial:
            dt = trial["T_K"] - full["T_K"]
            dx = 100*(trial["conversion"] - full["conversion"])
            diff = dict(case=row["case"], Nz=nz,
                        final_peak_difference_K=float(row["Tmax_C"])-float(ref["Tmax_C"]),
                        final_max_local_difference_K=abs(dt[-1]).max(),
                        max_local_difference_all_outputs_K=abs(dt).max(),
                        final_conversion_difference_pp=dx[-1],
                        max_conversion_difference_all_outputs_pp=abs(dx).max(),
                        time_relative_to_full=float(row["seconds"])/float(ref["seconds"]))
            writer = csv.DictWriter(out, fieldnames=diff)
            if i == 0:
                writer.writeheader()
            writer.writerow(diff)
