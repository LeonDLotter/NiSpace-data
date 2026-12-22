# %% Init
"""Reference dataset "grf-whitenoise": 5,000 spatially unstructured random brain maps.

Made with the same generator as "grf" (nispace.simulate) with alpha = 0, fwhm = 0, symmetry = 0
and smoothness_variation = 0: independent values at every fsLR vertex (cortex) and voxel
(subcortex, cerebellum), filled into the MNI152NLin6Asym 2 mm gray-matter mask. Kept separate
from "grf" so that grf is one self-contained design.

Run: python src/prep3_17_ref_grf-whitenoise.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from grf_utils import PARAMS, map_ids, map_seeds, generate_chunks, build_tables, write_collections

NAME = "grf-whitenoise"
N_MAPS = 5_000
SEED = 20261222        # same base seed as grf, stream 1

params = pd.DataFrame(0.0, index=pd.Index(map_ids(N_MAPS), name="map"), columns=PARAMS)
params["seed"] = map_seeds(SEED, N_MAPS, stream=1)

raw_dir = generate_chunks(NAME, params)
build_tables(NAME, raw_dir, params)
write_collections(NAME, {"All": params.index.tolist()})

# %%
