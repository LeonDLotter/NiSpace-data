# %% Init
"""Reference dataset "grf": 40,000 random brain maps (process GRFs from nispace.simulate).

Each map has its own parameters, drawn from a scrambled Sobol sequence (5 dimensions: alpha, fwhm,
two for the symmetry, smoothness variation) so that the parameter space is covered evenly:

- alpha = 4.5 * u^2: smoothness along the cortical surface, 0 (white noise) to 4.5. The square
  puts more maps at low alpha: uniform alpha and fwhm made the maps far smoother than real maps.
- fwhm = 60 * u^2 (mm): smoothness in the volume, 0 to 60 mm.
- symmetry: 1 (mirror-symmetric) for 15 % of the maps, else uniform in [0, 1].
- smoothness_variation: uniform in [0, 1].

The ranges cover the smoothness of the parcellated NiSpace reference maps (per dataset) and
extend to white noise and to maps smoother than any real one; the benchmark notebook "Random
maps: design and coverage" documents the choice. Regional variance, skew and cortex-subcortex
offsets are not part of the maps: nispace.datasets' GRF fetcher adds them on the fly.

Up to version 2 (git history), "grf" held box GRFs at four smoothness levels (alpha 0-3).

Run: python src/prep3_11_ref_grf.py  (generation ~3-4 h with 6 processes; tables ~10 min)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).parent))
from grf_utils import PARAMS, map_ids, map_seeds, generate_chunks, build_tables, write_collections

NAME = "grf"
N_MAPS = 40_000
SEED = 20261222        # Sobol scrambling and map seeds (stream 0; grf-whitenoise uses stream 1)
P_SYMMETRIC = 0.15     # share of exactly mirror-symmetric maps

# %% Parameters

with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)    # Sobol balance: n is not a power of 2
    u = qmc.Sobol(5, scramble=True, seed=SEED).random(N_MAPS)
params = pd.DataFrame({
    "alpha": 4.5 * u[:, 0] ** 2,
    "fwhm": 60.0 * u[:, 1] ** 2,
    "symmetry": np.where(u[:, 3] < P_SYMMETRIC, 1.0, u[:, 2]),
    "smoothness_variation": u[:, 4],
}, index=pd.Index(map_ids(N_MAPS), name="map")).round(6)  # rounded: the stored values reproduce the maps
params["seed"] = map_seeds(SEED, N_MAPS, stream=0)
assert list(params.columns[:4]) == PARAMS
print(params.describe().T[["min", "50%", "max"]])

# %% Generate (skips existing chunks) and build tables

raw_dir = generate_chunks(NAME, params)
build_tables(NAME, raw_dir, params)
write_collections(NAME, {"All": params.index.tolist()})

# %%
