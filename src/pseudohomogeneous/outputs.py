"""Write numeric reactor fields, run metadata and profile tables."""
import json
from pathlib import Path

import numpy as np
from src.postprocessing.excel_export import write_numeric_workbook


def write_outputs(prefix, species, arrays, summary, sheets):
    np.savez_compressed(str(prefix) + '.npz', species_order=np.asarray(species), **arrays)
    Path(str(prefix) + '.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    write_numeric_workbook(str(prefix) + '.xlsx', sheets)
