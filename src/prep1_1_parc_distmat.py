# %% Init

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from neuromaps import images

wd = Path(__file__).parent.parent
print(f"Working dir: {wd}")

# import NiSpace functions
from nispace.nulls import get_distance_matrix

# local utils
sys.path.insert(0, str(Path(__file__).parent))
from utils import load_parc_lists, save_csv_gz, parc_files, InputStamps, label_table_paths, N_JOBS

# nispace data path
nispace_source_data_path = wd

# all parcellations (aliases excluded)
PARCS, _, _ = load_parc_lists(wd)
print("PARCS:", PARCS)

# settings (part of the input stamps: changing them invalidates the matrices)
DIST_VERSION = 1  # rows/columns follow the parcel table (in the stamp), NaN for parcels without voxels


def expand_to_table(mat, present_values, table_values, what):
    """Distance matrix with one row/column per table parcel; NaN for parcels without voxels."""
    present_values = np.asarray(present_values).astype(int)
    table_values = np.asarray(table_values).astype(int)
    if not (len(present_values) == mat.shape[0] == mat.shape[1]):
        raise ValueError(f"{what}: {len(present_values)} parcels in the image, "
                         f"distance matrix {mat.shape}")
    unknown = np.setdiff1d(present_values, table_values)
    if unknown.size:
        raise ValueError(f"{what}: image values not in the parcel table: {unknown[:10]}")
    pos = np.searchsorted(table_values, present_values)
    out = np.full((len(table_values), len(table_values)), np.nan, dtype=mat.dtype)
    out[np.ix_(pos, pos)] = mat
    n_empty = len(table_values) - len(present_values)
    if n_empty:
        print(f"  {what}: {n_empty} table parcel(s) without voxels -> NaN rows/columns")
    return out

PARC_RESAMPLE = {"MNI152NLin2009cAsym": 2, "MNI152NLin6Asym": 2, "fsLR": "32k", "fsaverage": "41k"}

# %% Generate distance matrices

n_computed, n_fresh = 0, 0
for parc in PARCS:
    print("Parcellation:", parc)
    spaces = sorted(
        [s.name for s in (nispace_source_data_path / "parcellation" / parc).glob("*")
         if s.is_dir() and s.name != "plot"]
    )
    print("Available spaces:", spaces)
    stamps = InputStamps.for_parc(parc, scope="distmat")
    
    for space in spaces:
        print(parc, space)

        # skip if the parcellation image and table are unchanged (the table sets rows/columns)
        out_base = nispace_source_data_path / "parcellation" / parc / space / f"parc-{parc}_space-{space}"
        outputs = ([Path(f"{out_base}.dist.csv.gz")] if "mni" in space.lower() else
                   [Path(f"{out_base}_hemi-{h}.dist.csv.gz") for h in ("L", "R")])
        stamp = stamps.check(
            f"{space}/dist",
            files=parc_files(wd, parc, space, labels=True),
            params={"version": DIST_VERSION, "resample": PARC_RESAMPLE[space], "centroids": False,
                    "surf_euclidean": False, "dtype": "float32"},
            outputs=outputs,
        )
        if stamp is None:
            n_fresh += 1
            continue
        n_computed += 1
        
        # load
        if "mni" in space.lower():
            parc_loaded = images.load_nifti(
                nispace_source_data_path / "parcellation" / parc / space / 
                f"parc-{parc}_space-{space}.label.nii.gz"
            )
        else:
            parc_loaded = (
                images.load_gifti(nispace_source_data_path / "parcellation" / parc / space / 
                                  f"parc-{parc}_space-{space}_hemi-L.label.gii.gz"),
                images.load_gifti(nispace_source_data_path / "parcellation" / parc / space /    
                                  f"parc-{parc}_space-{space}_hemi-R.label.gii.gz")
            )
            
        # distance matrix 
        dist_mat = get_distance_matrix(
            parc_loaded, 
            parc_space=space,
            parc_resample=PARC_RESAMPLE[space],
            centroids=False,
            surf_euclidean=False,
            n_proc=N_JOBS,
            dtype=np.float32
        )
        tables = [pd.read_csv(p, sep="\t") for p in label_table_paths(wd, parc, space)]
        if not isinstance(dist_mat, tuple):
            parc_idc = np.trim_zeros(np.unique(parc_loaded.get_fdata()))
            dist_mat = expand_to_table(dist_mat, parc_idc, tables[0]["index"], f"{parc} {space}")
            save_csv_gz(pd.DataFrame(dist_mat),
                        nispace_source_data_path / "parcellation" / parc / space /
                        f"parc-{parc}_space-{space}.dist.csv.gz",
                        header=None, index=None)
        else:
            dist_mat = tuple(
                expand_to_table(dist_mat[i], np.trim_zeros(np.unique(parc_loaded[i].agg_data())),
                                tables[i]["index"], f"{parc} {space} {hemi}")
                for i, hemi in enumerate(["L", "R"])
            )
            for mat, hemi in zip(dist_mat, ["L", "R"]):
                save_csv_gz(pd.DataFrame(mat),
                            nispace_source_data_path / "parcellation" / parc / space /
                            f"parc-{parc}_space-{space}_hemi-{hemi}.dist.csv.gz",
                            header=None, index=None)
        stamps.write(f"{space}/dist", stamp)

print(f"[inputs] distmat: {n_computed} computed, {n_fresh} up to date")

# %%
