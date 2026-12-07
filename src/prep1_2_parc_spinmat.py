# %% Init

from pathlib import Path
import tempfile
import numpy as np
from neuromaps import images

wd = Path(__file__).parent.parent
print(f"Working dir: {wd}")

from nispace.nulls import generate_cornblath_mat, _img_density_for_neuromaps, CornblathMatrix

# local utils
import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils import load_parc_lists, parc_files, InputStamps

# nispace-data root
nispace_source_data_path = wd

# settings
N_PERM = 10000
SEED = 42
N_PROC = -1  # -1 = all available cores; gen_spinsamples is GIL-free (cKDTree), threads scale well
BATCH_SIZE = 100
SPIN_VERSION = 3  # bump when the computation or file format changes (invalidates all spin matrices)
# v3 (NiSpace 0.1.0): sparse float32 (nispace.nulls.CornblathMatrix, scipy sparse npz); v2 was
# dense float16 (n_perm, n, n): 5 GB per hemisphere in RAM for 1000-parcel parcellations
# v2 (NiSpace 0.1.0): rows normalized per destination parcel (= neuromaps spin_data);
# v1 normalized per source parcel (columns) and gave biased null maps

# all parcellations (aliases excluded)
PARCS, _, _ = load_parc_lists(wd)
print("PARCS:", PARCS)


# %% Generate Cornblath transition matrices

n_computed, n_fresh = 0, 0
for parc in PARCS:
    print(f"\n{'='*60}\nParcellation: {parc}")
    spaces = sorted(
        [s.name for s in (nispace_source_data_path / "parcellation" / parc).glob("*")
         if s.is_dir() and s.name != "plot"]
    )

    stamps = InputStamps.for_parc(parc, scope="spinmat")

    for space in spaces:
        # spin tests are surface-only
        if not space.startswith("fs"):
            continue
        print(f"\n  Space: {space}")

        # skip if the parcellation image is unchanged (label names do not affect spins)
        outputs = [
            nispace_source_data_path / "parcellation" / parc / space /
            f"parc-{parc}_space-{space}_hemi-{hemi}.spin.npz"
            for hemi in ("L", "R")
        ]
        stamp = stamps.check(
            f"{space}/spin",
            files=parc_files(wd, parc, space, labels=False),
            params={"version": SPIN_VERSION, "n_perm": N_PERM, "seed": SEED, "dtype": "float32", "format": "csr",
                    "batch_size": BATCH_SIZE},
            outputs=outputs,
        )
        if stamp is None:
            n_fresh += 1
            continue
        n_computed += 1

        # load parcellation label GIFTIs
        parc_lh = images.load_gifti(
            nispace_source_data_path / "parcellation" / parc / space /
            f"parc-{parc}_space-{space}_hemi-L.label.gii.gz"
        )
        parc_rh = images.load_gifti(
            nispace_source_data_path / "parcellation" / parc / space /
            f"parc-{parc}_space-{space}_hemi-R.label.gii.gz"
        )
        n_lh = len(np.trim_zeros(np.unique(parc_lh.darrays[0].data)))
        n_rh = len(np.trim_zeros(np.unique(parc_rh.darrays[0].data)))
        print(f"  Parcels: {n_lh} LH + {n_rh} RH = {n_lh + n_rh} total")

        density = _img_density_for_neuromaps((parc_lh, parc_rh))
        print(f"  Density: {density}")

        # generate Cornblath fractional transition matrices
        # T_lh, T_rh: CornblathMatrix, dense shape (N_PERM, n, n), sparse float32 weights
        print(f"  Generating {N_PERM} Cornblath transition matrices ...")
        with tempfile.TemporaryDirectory() as memmap_dir:
            T_lh, T_rh = generate_cornblath_mat(
                parc=(parc_lh, parc_rh),
                parc_space=space,
                n_perm=N_PERM,
                seed=SEED,
                n_proc=N_PROC,
                dtype=np.float32,
                memmap_dir=memmap_dir,
                batch_size=BATCH_SIZE,
            )
            assert T_lh.shape == (N_PERM, n_lh, n_lh), f"T_lh shape mismatch: {T_lh.shape}"
            assert T_rh.shape == (N_PERM, n_rh, n_rh), f"T_rh shape mismatch: {T_rh.shape}"
            assert T_lh.csr.dtype == np.float32 and T_rh.csr.dtype == np.float32

            for mat, hemi in zip([T_lh, T_rh], ["L", "R"]):
                out_path = (
                    nispace_source_data_path / "parcellation" / parc / space /
                    f"parc-{parc}_space-{space}_hemi-{hemi}.spin.npz"
                )
                mat.save(out_path)
                back = CornblathMatrix.load(out_path)
                assert back.shape == mat.shape and back.csr.nnz == mat.csr.nnz

        stamps.write(f"{space}/spin", stamp)
        print(f"saved hemi-L {T_lh.shape}, hemi-R {T_rh.shape}")

print(f"\n[inputs] spinmat: {n_computed} computed, {n_fresh} up to date")
print("Done.")

# %%
