"""Place beside compare_film.py from film_1d and run: uv run python run_417K.py"""
import json
from pathlib import Path
import numpy as np
from compare_film import run

cfg = json.loads(Path("configs/reference_430K.json").read_text())
cfg["cooling"]["temperature_K"] = 417.0
cfg["reactor"]["Nz"] = 128
out = Path("results/near417")
out.mkdir(exist_ok=True, parents=True)
for film in (False, True):
    run(cfg, film, np.linspace(0, 300, 301), out)
