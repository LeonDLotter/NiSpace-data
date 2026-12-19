# %% Init

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import nibabel as nib
from scipy import fftpack
from joblib import Parallel, delayed
from tqdm import tqdm
from nilearn.image import math_img

wd = Path(__file__).parent.parent
print(f"Working dir: {wd}")

# import NiSpace functions
from nispace.parcellate import Parcellater

# local utils
sys.path.insert(0, str(Path(__file__).parent))
from utils import (load_parc_lists, load_parc, load_parc_table, DATASET_PARCELLATE_KWARGS, save_csv_gz,
                   parc_files, InputStamps, N_JOBS)

# nispace data path
nispace_source_data_path = wd

# external drive where raw GRF NIfTI maps are stored (v2: padded maps; v1 maps were in .../grf)
grf_data_path = Path("/Volumes/data_m2_2tb/data/grf_v2")
if not grf_data_path.exists():
    raise FileNotFoundError(f"GRF data path not found: {grf_data_path}")

# parcellations
PARCS, PARCS_CX, PARCS_SC = load_parc_lists(wd)
print("PARCS:", PARCS)

# %% Functions to generate random voxel-wise maps
# Adapted from: https://github.com/netneurolab/markello_spatialnulls/blob/master/parspin/parspin/spatial.py
# Cite: https://doi.org/10.1016/j.neuroimage.2021.118052

def _fftind(x, y, z):
    k_ind = np.mgrid[:x, :y, :z]
    zero = np.array([int((n + 1) / 2) for n in [x, y, z]])
    while zero.ndim < k_ind.ndim:
        zero = np.expand_dims(zero, -1)
    k_ind = fftpack.fftshift(k_ind - zero)
    return k_ind


def gaussian_random_field(x, y, z, noise=None, alpha=3.0, normalize=True, seed=None):
    """Generate a Gaussian random field with a k-space power law.

    The Fourier amplitude is |k|^(-alpha), so the power spectrum is |k|^(-2*alpha).
    The field is periodic in all three dimensions (FFT on the given box): generate it on a
    larger box and crop it to avoid wrap-around correlations (see `generate_grf`).

    Based on code from Burt et al., 2020, NeuroImage.
    """
    rs = np.random.default_rng(seed)

    if not alpha:
        return rs.normal(size=(x, y, z))

    assert alpha > 0

    k_idx = _fftind(x, y, z)
    amplitude = np.power(
        np.sum([k ** 2 for k in k_idx], axis=0) + 1e-10, -alpha / 2.0
    )
    amplitude[0, 0, 0] = 0

    if noise is None:
        noise = rs.normal(size=(x, y, z))
    elif noise.shape != (x, y, z):
        try:
            noise = noise.reshape(x, y, z)
        except ValueError:
            raise ValueError(f"Provided noise cannot be reshaped to ({x}, {y}, {z})")

    gfield = np.fft.ifftn(np.fft.fftn(noise) * amplitude).real

    if normalize:
        return (gfield - gfield.mean()) / gfield.std()
    return gfield


# %% Setup

# reference space: 2mm MNI152NLin6Asym
space = "MNI152NLin6Asym"
mask_img = nib.load(wd / "template" / space / "map" / "brainmask" / f"tpl-{space}_desc-brainmask_res-2mm.nii.gz")

# box padding factor: the FFT field is periodic, so it is generated on a box PAD times the size of
# the brain box and cropped. Without padding (GRF_VERSION 1) opposite faces of the box were
# correlated, which distorted null-model benchmarks for smooth maps. For alpha >= 1.5 the largest
# scales dominate the power, so the smoothness of the cropped maps also depends on PAD.
PAD = 2

# generate + mask one GRF and return a float32 NIfTI
def generate_grf(alpha, seed, mirrored=True):
    rng = np.random.default_rng(seed)
    x, y, z = mask_img.shape
    f = PAD if alpha else 1  # white noise (alpha = 0) needs no padding; maps identical to v1
    grf = gaussian_random_field(f * x, f * y, f * z, alpha=alpha, normalize=True, seed=rng)
    grf = grf[:x, :y, :z]
    if mirrored:
        idx = grf.shape[0] // 2
        grf_mirr = np.zeros(grf.shape, dtype=grf.dtype)
        grf_mirr[:idx]    = grf[:idx]
        grf_mirr[idx+1:]  = grf[:idx][::-1]
        grf = grf_mirr
    grf *= mask_img.get_fdata()
    return nib.Nifti1Image(grf.astype(np.float32), mask_img.affine)


# settings
alphas = [0.0, 1.0, 2.0, 3.0]
n_grf  = {alpha: 10000 for alpha in alphas}
overwrite_niftis = False  # the maps are fully determined by alpha + seed; regenerate only if lost
# bump when generate_grf or the parcellation step changes (invalidates all grf tables; the maps
# themselves are not hashed - 40k files). 2: padded box (PAD), new grf_data_path
GRF_VERSION = 2

# %% Phase 1 — generate and save GRF maps to external drive

print("=== Phase 1: generating GRF maps ===")
grf_data_path.mkdir(parents=True, exist_ok=True)


def _gen_and_save(alpha, seed):
    out = grf_data_path / f"alpha-{alpha:.1f}_seed-{seed:04d}.nii.gz"
    if out.exists() and not overwrite_niftis:
        return
    img = generate_grf(alpha=alpha, seed=seed)
    math_img("img.astype(np.float32)", img=img).to_filename(out)


for alpha in alphas:
    print(f"Alpha {alpha} ...")
    Parallel(n_jobs=N_JOBS)(
        delayed(_gen_and_save)(alpha, seed)
        for seed in tqdm(range(n_grf[alpha]), desc=f"alpha={alpha}")
    )


# %% Phase 2 — parcellate from disk using Parcellater

print("=== Phase 2: parcellating GRF maps ===")

# ordered list of all map paths and their labels
map_paths  = [grf_data_path / f"alpha-{a:.1f}_seed-{s:04d}.nii.gz"
              for a in alphas for s in range(n_grf[a])]
map_labels = [f"alpha-{a:.1f}_seed-{s:04d}" for a in alphas for s in range(n_grf[a])]

stamps = InputStamps.for_dataset("grf")
stamps.warn_orphans(PARCS)
for parc_name in PARCS:
    print(parc_name)

    out_path = nispace_source_data_path / "reference" / "grf" / "tab" / f"dset-grf_parc-{parc_name}.csv.gz"
    stamp = stamps.check(
        parc_name,
        files=parc_files(wd, parc_name, space),
        params={"version": GRF_VERSION, "alphas": alphas, "n_grf": n_grf, "space": space,
                "kwargs": DATASET_PARCELLATE_KWARGS["grf"]},
        outputs=[out_path],
    )
    if stamp is None:
        continue

    parc_img = load_parc(wd, parc_name, space)
    table    = load_parc_table(wd, parc_name, space)
    labels   = table["name"].tolist()

    # parcel table values: parcels of the table without voxels (Glasser H) -> NaN columns
    parcellater = Parcellater(
        parcellation=parc_img,
        space=space,
        resampling_target="data",
        parcellation_idc=table["index"].to_numpy(),
    ).fit()

    def _parcellate(map_path):
        return parcellater.transform(
            data=map_path,
            space=space,
            **DATASET_PARCELLATE_KWARGS["grf"],
        ).astype(np.float16)

    data = Parallel(n_jobs=N_JOBS)(
        delayed(_parcellate)(mp)
        for mp in tqdm(map_paths, desc=parc_name)
    )

    df = pd.DataFrame(
        np.stack(data).astype(np.float16),
        index=pd.Index(map_labels, name="map"),
        columns=labels,
        dtype=np.float16,
    )
    save_csv_gz(df, out_path)
    stamps.write(parc_name, stamp)
    print(f"  Saved {df.shape} → {out_path.name}")

stamps.summary()


# %% Collections

from nispace.io import write_json

ref_dir = nispace_source_data_path / "reference" / "grf"

# All
pd.Series(map_labels, name="map").to_csv(ref_dir / "collection-All.collect", index=False)

# Alpha0 (no spatial autocorrelation)
all_grf = pd.Series(map_labels, name="map")
all_grf.loc[all_grf.str.contains("alpha-0.0")].to_csv(ref_dir / "collection-Alpha0.collect", index=False)

# ByAlpha
write_json(
    {f"alpha-{a}": [idx for idx in map_labels if idx.startswith(f"alpha-{a:.01f}")] for a in alphas},
    ref_dir / "collection-ByAlpha.collect",
)

# ByAlpha1000
write_json(
    {f"alpha-{a}": [idx for idx in map_labels if idx.startswith(f"alpha-{a:.01f}")][:1000] for a in alphas},
    ref_dir / "collection-ByAlpha1000.collect",
)

# %%
