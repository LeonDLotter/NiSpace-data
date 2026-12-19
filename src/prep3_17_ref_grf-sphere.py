# %% Init
"""GRF-Sphere: the fields of the "grf" dataset sampled on a sphere instead of the folded cortex.

The 3D Gaussian random fields are those of prep3_11_ref_grf.py (same alphas and seeds, padded box),
before mirroring and masking. Each field is sampled (linear interpolation) at the vertices of the
fsLR 32k left sphere, scaled to a radius of 45 mm and centred in the box. The right hemisphere gets
the same vertex values (the fsLR right sphere is the mirrored left sphere), so the maps are mirrored
like the grf maps. Parcel values = mean over the parcel's vertices; cortical parcellations only,
from their fsLR versions.

Unlike "grf" (fields sampled in the volume; smooth in 3D, which the folded cortex makes rough along
the surface), these maps are smooth along the surface: the ground truth for surface null models.

Phase 1 writes the vertex values (float32, left sphere) in chunks to an external drive; phase 2
parcellates them.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import nibabel as nib
import scipy.sparse as sp
from scipy import fftpack
from scipy.ndimage import map_coordinates
from joblib import Parallel, delayed
from tqdm import tqdm

wd = Path(__file__).parent.parent
print(f"Working dir: {wd}")

sys.path.insert(0, str(Path(__file__).parent))
from utils import (load_parc_lists, load_parc, label_table_paths, save_csv_gz, parc_files, InputStamps,
                   N_JOBS)

vert_data_path = Path("/Volumes/data_m2_2tb/data/grf_sphere_v1")
if not vert_data_path.parent.exists():
    raise FileNotFoundError(f"External drive not found: {vert_data_path.parent}")

_, PARCS_CX, _ = load_parc_lists(wd)
PARCS = [p for p in PARCS_CX if (wd / "parcellation" / p / "fsLR").is_dir()]
print("PARCS:", PARCS)

# settings (fields as prep3_11_ref_grf.py GRF_VERSION 2)
space = "MNI152NLin6Asym"
mask_img = nib.load(wd / "template" / space / "map" / "brainmask" / f"tpl-{space}_desc-brainmask_res-2mm.nii.gz")
VOXEL_MM = 2.0
PAD = 2
alphas = [0.0, 1.0, 2.0, 3.0]
n_grf = 10000
CHUNK = 500
RADIUS_MM = 45   # sphere radius; chosen in the NiSpace exploration (_explore/grf_sampling)
# bump when the fields, the sampling or the parcellation step change (invalidates all tables)
GRF_SPHERE_VERSION = 1

sphere = nib.load(wd / "template" / "fsLR" / "map" / "sphere" / "tpl-fsLR_desc-sphere_res-32k_hemi-L.surf.gii")
SPHERE = sphere.darrays[0].data.astype(np.float64)
SPHERE /= np.linalg.norm(SPHERE, axis=1, keepdims=True)
N_VERT = len(SPHERE)


# %% Fields (= prep3_11_ref_grf.py; amplitude computed once per alpha)

def _fftind(x, y, z):
    k_ind = np.mgrid[:x, :y, :z]
    zero = np.array([int((n + 1) / 2) for n in [x, y, z]])
    while zero.ndim < k_ind.ndim:
        zero = np.expand_dims(zero, -1)
    return fftpack.fftshift(k_ind - zero)


def _amplitude(shape, alpha):
    k_idx = _fftind(*shape)
    amplitude = np.power(np.sum([k ** 2 for k in k_idx], axis=0) + 1e-10, -alpha / 2.0)
    amplitude[0, 0, 0] = 0
    return amplitude


def sphere_values(alpha, seed, amplitude):
    """Vertex values (left sphere) of the unmirrored field of prep3_11 (alpha, seed)."""
    x, y, z = mask_img.shape
    f = PAD if alpha else 1
    shape = (f * x, f * y, f * z)
    rs = np.random.default_rng(np.random.default_rng(seed))  # as generate_grf -> gaussian_random_field
    if not alpha:
        field = rs.normal(size=shape)
    else:
        g = np.fft.ifftn(np.fft.fftn(rs.normal(size=shape)) * amplitude).real
        field = (g - g.mean()) / g.std()
    centre = (np.array(shape) - 1) / 2
    ijk = (centre + SPHERE * (RADIUS_MM / VOXEL_MM)).T
    return map_coordinates(field, ijk, order=1, mode="nearest").astype(np.float32)


def _chunk_path(alpha, i):
    return vert_data_path / f"alpha-{alpha:.1f}_chunk-{i:02d}.npy"


def _gen_chunk(alpha, i):
    out = _chunk_path(alpha, i)
    if out.exists():
        return
    x, y, z = mask_img.shape
    f = PAD if alpha else 1
    amplitude = _amplitude((f * x, f * y, f * z), alpha) if alpha else None
    vals = np.stack([sphere_values(alpha, s, amplitude) for s in range(i * CHUNK, (i + 1) * CHUNK)])
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, vals)
    tmp.rename(out)


# %% Phase 1 — vertex values to the external drive

print("=== Phase 1: sphere vertex values ===")
vert_data_path.mkdir(exist_ok=True)
n_chunks = n_grf // CHUNK
jobs = [(a, i) for a in alphas for i in range(n_chunks) if not _chunk_path(a, i).exists()]
print(f"{len(jobs)} of {len(alphas) * n_chunks} chunks to generate")
Parallel(n_jobs=N_JOBS)(delayed(_gen_chunk)(a, i) for a, i in tqdm(jobs))


# %% Phase 2 — parcellate

print("=== Phase 2: parcellating ===")
map_labels = [f"alpha-{a:.1f}_seed-{s:04d}" for a in alphas for s in range(n_grf)]
chunk_files = [_chunk_path(a, i) for a in alphas for i in range(n_chunks)]
VERT = None  # loaded on first use (40000 x 32492 float32, 5.2 GB)

stamps = InputStamps.for_dataset("grf-sphere")
stamps.warn_orphans(PARCS)
for parc_name in PARCS:
    print(parc_name)
    out_path = wd / "reference" / "grf-sphere" / "tab" / f"dset-grf-sphere_parc-{parc_name}.csv.gz"
    stamp = stamps.check(
        parc_name,
        files=parc_files(wd, parc_name, "fsLR"),
        params={"version": GRF_SPHERE_VERSION, "alphas": alphas, "n_grf": n_grf, "pad": PAD,
                "radius_mm": RADIUS_MM, "sphere": "fsLR 32k L"},
        outputs=[out_path],
    )
    if stamp is None:
        continue
    if VERT is None:
        VERT = np.concatenate([np.load(f) for f in chunk_files])
        assert VERT.shape == (len(map_labels), N_VERT)

    # parcel-mean operator per hemisphere, rows in label-table order (parcels without vertices -> NaN)
    cols, names = [], []
    for img, tab_path in zip(load_parc(wd, parc_name, "fsLR"), label_table_paths(wd, parc_name, "fsLR")):
        vl = np.asarray(img.agg_data()).astype(int)
        assert len(vl) == N_VERT
        table = pd.read_csv(tab_path, sep="\t", dtype={"name": str})
        pids, names = table["index"].to_numpy(), names + table["name"].tolist()
        rows, verts = [], []
        for j, pid in enumerate(pids):
            v = np.flatnonzero(vl == pid)
            rows.append(np.full(len(v), j)), verts.append(v)
        rows, verts = np.concatenate(rows), np.concatenate(verts)
        counts = np.bincount(rows, minlength=len(pids)).astype(float)
        op = sp.csr_matrix((1 / counts[rows], (rows, verts)), shape=(len(pids), N_VERT))
        m = np.concatenate([(op @ VERT[b:b + 2000].T).T for b in range(0, len(VERT), 2000)])
        m[:, counts == 0] = np.nan
        cols.append(m)
    data = np.concatenate(cols, axis=1)

    df = pd.DataFrame(data.astype(np.float16), index=pd.Index(map_labels, name="map"),
                      columns=names, dtype=np.float16)
    save_csv_gz(df, out_path)
    stamps.write(parc_name, stamp)
    print(f"  Saved {df.shape} → {out_path.name}")

stamps.summary()


# %% Collections (as grf)

from nispace.io import write_json

ref_dir = wd / "reference" / "grf-sphere"
pd.Series(map_labels, name="map").to_csv(ref_dir / "collection-All.collect", index=False)
all_grf = pd.Series(map_labels, name="map")
all_grf.loc[all_grf.str.contains("alpha-0.0")].to_csv(ref_dir / "collection-Alpha0.collect", index=False)
write_json(
    {f"alpha-{a}": [idx for idx in map_labels if idx.startswith(f"alpha-{a:.01f}")] for a in alphas},
    ref_dir / "collection-ByAlpha.collect",
)
write_json(
    {f"alpha-{a}": [idx for idx in map_labels if idx.startswith(f"alpha-{a:.01f}")][:1000] for a in alphas},
    ref_dir / "collection-ByAlpha1000.collect",
)

# %%
