"""Shared code of the random-map datasets grf (prep3_11) and grf-whitenoise (prep3_17).

The maps come from the NiSpace toolbox (nispace.simulate, process GRFs). Each dataset is made in
two steps:

1. Generation: in-mask voxel values (float32, MNI152NLin6Asym 2 mm gray-matter mask) are stored
   on the external drive as .npy chunks of CHUNK maps, next to the mask image, the parameter
   table (parameters + seed per map) and a manifest (NiSpace version). Existing chunks are kept;
   a reproducibility check regenerates maps and compares them with the stored ones.
2. Tables: parcel means (float16 csv.gz) for all library parcellations, always computed from the
   stored chunks. The parameter table is published as the dataset's map_info.csv.
"""

import json
import os
import time
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

import nispace
from nispace.simulate import GRFGenerator, generate_grf_maps, _parcel_means, _resample_nearest
from nispace.stats.misc import _child_seed_ints

from utils import WD, load_parc_lists, load_parc, load_parc_table, save_csv_gz, parc_files, InputStamps

SPACE = "MNI152NLin6Asym"
RAW_ROOT = "/Volumes/data_m2_2tb/data/grf_v3"   # process GRFs (v1/v2: grf, grf_v2 - box GRFs)
CHUNK = 1000                                     # maps per .npy chunk
PARAMS = ["alpha", "fwhm", "symmetry", "smoothness_variation"]
N_GEN_JOBS = 6                                   # ~1 GB memory per process
N_TAB_JOBS = 4                                   # each process holds one chunk (~0.65 GB)
# bump when the generation (nispace.simulate) or the table step changes; invalidates all tables
GRF_VERSION = 3
GMMASK = WD / "template" / SPACE / "map" / "gmmask" / f"tpl-{SPACE}_desc-gmmask_res-2mm.nii.gz"


def map_seeds(seed, n, stream):
    """Per-map integer seeds: children of SeedSequence(seed) in a dataset-specific stream."""
    return np.asarray(_child_seed_ints(seed, n, stream=stream), dtype=np.int64)


def map_ids(n):
    return [f"grf-{i:05d}" for i in range(n)]


def _chunk_path(raw_dir, k):
    return raw_dir / f"chunk-{k:03d}.npy"


def _n_chunks(n):
    return -(-n // CHUNK)


def _check_mask(gen):
    """The generator's mask must be the repo's gray-matter mask (gmmask)."""
    repo = np.asarray(nib.load(GMMASK).dataobj) > 0
    ref = nib.load(GMMASK)
    if not (np.array_equal(gen._G.mask, repo) and np.allclose(gen._G.affine, ref.affine)):
        raise RuntimeError(f"nispace.simulate's mask differs from {GMMASK.relative_to(WD)} "
                           f"({gen._G.mask.sum()} vs {repo.sum()} voxels)")
    return gen.mask_img


def _write_or_compare_params(path, params):
    if path.exists():
        old = pd.read_csv(path, index_col=0)
        if not (old.index.equals(params.index) and np.allclose(old[PARAMS].to_numpy(), params[PARAMS].to_numpy(),
                                                              rtol=0, atol=0)
                and np.array_equal(old["seed"].to_numpy(), params["seed"].to_numpy())):
            raise RuntimeError(f"{path} exists with different parameters; move it away to regenerate")
    else:
        params.to_csv(path)


def _check_values(v, k):
    if not np.all(np.isfinite(v)):
        raise RuntimeError(f"chunk {k}: non-finite values")
    m, s = v.mean(1), v.std(1)
    if np.abs(m).max() > 1e-3 or np.abs(s - 1).max() > 1e-3:
        raise RuntimeError(f"chunk {k}: maps not z-scored (|mean| {np.abs(m).max():.2g}, sd {s.min():.4f}-{s.max():.4f})")


def generate_chunks(name, params):
    """Generate the maps of a dataset into .npy chunks (skips existing chunks). Returns raw_dir."""
    raw_dir = Path(RAW_ROOT) / name
    raw_dir.mkdir(parents=True, exist_ok=True)
    gen = GRFGenerator(verbose=False)
    mask_img = _check_mask(gen)
    mask_img.to_filename(raw_dir / "mask.nii.gz")
    _write_or_compare_params(raw_dir / "params.csv", params)

    n = len(params)
    todo = [k for k in range(_n_chunks(n)) if not _chunk_path(raw_dir, k).exists()]
    print(f"=== {name}: {n} maps, {_n_chunks(n)} chunks, {len(todo)} to generate -> {raw_dir}")
    for k in todo:
        t0 = time.time()
        sub = params.iloc[k * CHUNK:(k + 1) * CHUNK]
        vals, _ = generate_grf_maps(len(sub), **{p: sub[p].to_numpy() for p in PARAMS},
                                    seed=sub["seed"].to_numpy(), n_proc=N_GEN_JOBS, verbose=False)
        _check_values(vals, k)
        out = _chunk_path(raw_dir, k)
        tmp = out.with_name(out.stem + ".tmp.npy")
        np.save(tmp, vals.astype(np.float32))
        os.replace(tmp, out)
        print(f"  chunk {k:03d}: {len(sub)} maps in {time.time() - t0:.0f} s", flush=True)

    manifest = raw_dir / "manifest.json"
    info = {"dataset": name, "n_maps": n, "chunk": CHUNK, "grf_version": GRF_VERSION,
            "space": SPACE, "n_voxels": int(gen._G.n_vox)}
    if todo or not manifest.exists():
        info["nispace_version"] = nispace.__version__
        info["nispace_commit"] = getattr(nispace, "__commit__", None)
        manifest.write_text(json.dumps(info, indent=1) + "\n")
    check_reproducible(raw_dir, params, gen)
    return raw_dir


def check_reproducible(raw_dir, params, gen, n_check=3):
    """Regenerate the first map, the last map and random maps and compare them with the chunks."""
    n = len(params)
    rng = np.random.default_rng(0)
    idx = sorted({0, n - 1, *rng.choice(n, n_check, replace=False).tolist()})
    worst = 0.0
    for i in idx:
        r = params.iloc[i]
        v = gen.generate(**{p: float(r[p]) for p in PARAMS}, seed=int(r["seed"]))
        stored = np.load(_chunk_path(raw_dir, i // CHUNK), mmap_mode="r")[i % CHUNK]
        worst = max(worst, float(np.abs(v - stored).max()))
    if worst > 1e-5:
        raise RuntimeError(f"{raw_dir.name}: regenerated maps differ from the stored chunks "
                           f"(max |diff| {worst:.2g}); the generator changed - bump GRF_VERSION and regenerate")
    print(f"  reproducible: {len(idx)} maps regenerated, max |diff| {worst:.1g}")


def _voxel_labels(parc_name, mask_img):
    """Parcel value of each mask voxel (0 = none), parcel values and names of the repo label table."""
    img = load_parc(WD, parc_name, SPACE)
    table = load_parc_table(WD, parc_name, SPACE)
    lab = np.rint(np.asarray(_resample_nearest(img, mask_img).dataobj)).astype(np.int64)
    inside = lab[np.asarray(mask_img.dataobj) > 0]
    vals = table["index"].to_numpy(np.int64)
    empty = [nm for nm, v in zip(table["name"], vals) if not np.any(inside == v)]
    if empty:
        print(f"  WARNING {parc_name}: {len(empty)} parcel(s) without voxels in the mask -> NaN: {empty[:10]}")
    n_all, n_in = np.isin(lab, vals).sum(), np.isin(inside, vals).sum()
    return inside, vals, table["name"].astype(str).tolist(), 1 - n_in / n_all


def _chunk_means(path, parcel_idx):
    v = np.load(path)
    return [_parcel_means(v, lab, vals).astype(np.float32) for lab, vals in parcel_idx]


def build_tables(name, raw_dir, params):
    """Parcellated tables (float16 csv.gz) of all library parcellations from the stored chunks,
    and the map_info.csv (parameters per map)."""
    PARCS, _, _ = load_parc_lists(WD)
    ref_dir = WD / "reference" / name
    (ref_dir / "tab").mkdir(parents=True, exist_ok=True)
    mask_img = nib.load(raw_dir / "mask.nii.gz")
    n = len(params)
    chunks = [_chunk_path(raw_dir, k) for k in range(_n_chunks(n))]
    missing = [c.name for c in chunks if not c.exists()]
    if missing:
        raise FileNotFoundError(f"{name}: chunks missing: {missing[:5]}")

    # metadata: one row per map (parameters + seed)
    params.to_csv(ref_dir / "map_info.csv")

    stamps = InputStamps.for_dataset(name)
    stamps.warn_orphans(PARCS)
    todo = {}
    for parc in PARCS:
        out = ref_dir / "tab" / f"dset-{name}_parc-{parc}.csv.gz"
        stamp = stamps.check(
            parc,
            files=parc_files(WD, parc, SPACE) + [GMMASK, ref_dir / "map_info.csv"],
            params={"version": GRF_VERSION, "n_maps": n, "chunk": CHUNK, "space": SPACE},
            outputs=[out],
        )
        if stamp is not None:
            todo[parc] = (out, stamp)
    if not todo:
        stamps.summary()
        return

    parcel_info = {}
    for parc in todo:
        inside, vals, names, frac_out = _voxel_labels(parc, mask_img)
        parcel_info[parc] = (inside, vals, names)
        if frac_out > 0.005:
            print(f"  {parc}: {100 * frac_out:.1f} % of the parcellation's voxels outside the mask")
    idx = [parcel_info[p][:2] for p in todo]
    res = Parallel(n_jobs=N_TAB_JOBS)(delayed(_chunk_means)(c, idx) for c in tqdm(chunks, desc=f"{name} tables"))
    index = pd.Index(map_ids(n), name="map")
    if not index.equals(params.index):
        raise RuntimeError("map index mismatch")
    for j, (parc, (out, stamp)) in enumerate(todo.items()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # NaN columns of empty parcels
            data = np.concatenate([r[j] for r in res]).astype(np.float16)
        df = pd.DataFrame(data, index=index, columns=parcel_info[parc][2], dtype=np.float16)
        save_csv_gz(df, out)
        stamps.write(parc, stamp)
        print(f"  {parc}: {df.shape} -> {out.name} ({out.stat().st_size / 1e6:.1f} MB)")
    stamps.summary()


def write_collections(name, collections):
    """collections: {name: list of map ids} -> collection-<name>.collect (one column 'map')."""
    ref_dir = WD / "reference" / name
    for cname, ids in collections.items():
        pd.Series(ids, name="map").to_csv(ref_dir / f"collection-{cname}.collect", index=False)
