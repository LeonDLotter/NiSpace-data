"""Shared helpers for nispace-data prep scripts."""

import gzip
import hashlib
import json
import os
import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from neuromaps import images as neuro_images
import templateflow.api as tflow


def tflow_get(*args, name_filter=None, **kwargs):
    """Call tflow.get() and enforce exactly one result.

    `name_filter` is an optional substring matched against the filename for
    entities (e.g. 'seg', 'scale') that pybids does not index as BIDS entities.
    """
    result = tflow.get(*args, **kwargs)
    if result is None:
        raise FileNotFoundError(f"tflow.get({args}, {kwargs}) returned nothing")
    if isinstance(result, list):
        if name_filter:
            result = [f for f in result if name_filter in f.name]
        if len(result) != 1:
            raise ValueError(
                f"tflow.get({args}, {kwargs}) returned {len(result)} files"
                + (f" after filtering for '{name_filter}'" if name_filter else "")
                + ", expected 1:\n" + "\n".join(f"  {p}" for p in result)
            )
        return result[0]
    return result


def load_parc_lists(wd):
    """Return (PARCS, PARCS_CX, PARCS_SC) from per-entity parc.yaml files.

    PARCS   : all real parcellation names (alias entries excluded), sorted.
    PARCS_CX: parcellations with level=='cortex'.
    PARCS_SC: parcellations with level=='subcortex'.
    """
    wd = Path(wd)
    PARCS, PARCS_CX, PARCS_SC = [], [], []
    for d in sorted((wd / "parcellation").glob("*")):
        if not d.is_dir():
            continue
        yml = d / "parc.yaml"
        if not yml.exists():
            continue
        cfg = yaml.safe_load(yml.read_text())
        if "alias" in cfg:
            continue
        PARCS.append(cfg["name"])
        if cfg.get("level") == "cortex":
            PARCS_CX.append(cfg["name"])
        elif cfg.get("level") == "subcortex":
            PARCS_SC.append(cfg["name"])
    return PARCS, PARCS_CX, PARCS_SC


def load_ref_lists(wd):
    """Return (REFS, REFS_CX, REFS_MAP, REFS_TAB) from per-entity ref.yaml files.

    REFS    : all reference dataset names, sorted.
    REFS_CX : datasets with cortex_only: true.
    REFS_MAP: datasets that have a maps: section (map+tab datasets).
    REFS_TAB: datasets without maps: (tab-only datasets).
    """
    wd = Path(wd)
    REFS, REFS_CX, REFS_MAP, REFS_TAB = [], [], [], []
    for d in sorted((wd / "reference").glob("*")):
        if not d.is_dir():
            continue
        yml = d / "ref.yaml"
        if not yml.exists():
            continue
        cfg = yaml.safe_load(yml.read_text())
        name = cfg["name"]
        REFS.append(name)
        if cfg.get("cortex_only", False):
            REFS_CX.append(name)
        if "maps" in cfg:
            REFS_MAP.append(name)
        else:
            REFS_TAB.append(name)
    return REFS, REFS_CX, REFS_MAP, REFS_TAB


# parallel processes for all prep scripts (joblib workers / n_proc)
N_JOBS = 8


def load_parc(wd, parc_name, space):
    """Load a parcellation from disk.

    Returns a NIfTI image for MNI spaces or a (L, R) gifti tuple for surface spaces.
    """
    wd = Path(wd)
    base = wd / "parcellation" / parc_name / space
    if "mni" in space.lower():
        return neuro_images.load_nifti(base / f"parc-{parc_name}_space-{space}.label.nii.gz")
    return (
        neuro_images.load_gifti(base / f"parc-{parc_name}_space-{space}_hemi-L.label.gii.gz"),
        neuro_images.load_gifti(base / f"parc-{parc_name}_space-{space}_hemi-R.label.gii.gz"),
    )


def label_table_paths(wd, parc_name, space):
    """Label table path(s) of one space: one for MNI, (L, R) for surfaces."""
    base = Path(wd) / "parcellation" / parc_name / space
    if "mni" in space.lower():
        return [base / f"parc-{parc_name}_space-{space}.label.tsv"]
    return [base / f"parc-{parc_name}_space-{space}_hemi-{h}.label.tsv" for h in ("L", "R")]


def write_label_table(path, values, names):
    """Write a parcel table (BIDS dseg.tsv style: columns ``index`` = image value, ``name``),
    rows in ascending value order, and verify it from disk."""
    values = np.asarray(values, dtype=int)
    names = [str(n) for n in names]
    if len(values) != len(names):
        raise ValueError(f"{path}: {len(values)} values for {len(names)} names")
    if np.any(np.diff(values) <= 0):
        raise ValueError(f"{path}: values must be strictly ascending")
    df = pd.DataFrame({"index": values, "name": names})
    df.to_csv(path, sep="\t", index=False, lineterminator="\n")
    back = pd.read_csv(path, sep="\t", dtype={"name": str})
    if back["index"].tolist() != values.tolist() or back["name"].tolist() != names:
        raise ValueError(f"{path}: table read back differs from what was written")
    return df


def load_parc_table(wd, parc_name, space):
    """Parcel table of one space as a DataFrame (``index``, ``name``), in ascending value order.

    For surface spaces concatenates L then R (global values, L < R). Pass it as
    ``parc_labels`` to ``nispace.io.parcellate_data`` (or its ``index`` column as
    ``Parcellater(parcellation_idc=...)``): parcels of the table without voxels then give NaN
    columns instead of shifting the labels.
    """
    df = pd.concat([pd.read_csv(p, sep="\t", dtype={"name": str})
                    for p in label_table_paths(wd, parc_name, space)], ignore_index=True)
    if np.any(np.diff(df["index"].to_numpy()) <= 0):
        raise ValueError(f"{parc_name} {space}: label table values not strictly ascending")
    return df


def load_parc_labels(wd, parc_name, space):
    """Load parcellation labels as a numpy str array (label table names, value order).

    For surface spaces concatenates L then R labels.
    """
    return load_parc_table(wd, parc_name, space)["name"].to_numpy(dtype=str)


def save_csv_gz(df, path, **kwargs):
    """Save DataFrame to .csv.gz with a fixed gzip mtime for git-stable output."""
    df.to_csv(path, compression={"method": "gzip", "mtime": 1}, **kwargs)


CIFTI_CORTEX = {"CIFTI_STRUCTURE_CORTEX_LEFT": "L", "CIFTI_STRUCTURE_CORTEX_RIGHT": "R"}


def _load_cifti(path):
    """nib.load for CIFTI-2 files, tolerating zero pixdim entries.

    Older wb_command versions wrote pixdim = 0 for the CIFTI dimensions (e.g. the HCP S1200
    group-average dscalars: pixdim[4:8] = 0). nibabel >= 5.5 rejects zero zooms on load
    ("zooms must be positive"). pixdim carries no information in CIFTI, so zero entries are
    set to 1 in an in-memory copy of the header; the data are untouched.
    """
    import nibabel as nib
    from nibabel.spatialimages import HeaderDataError

    try:
        return nib.load(path)
    except HeaderDataError:
        return nib.Cifti2Image.from_bytes(_cifti_bytes_pixdim_fixed(path))


def _cifti_bytes_pixdim_fixed(path):
    """Bytes of a CIFTI-2 file with zero pixdim entries set to 1 (see _load_cifti)."""
    import io
    import nibabel as nib

    raw = bytearray(Path(path).read_bytes())
    hdr = nib.Nifti2Header.from_fileobj(io.BytesIO(raw), check=False)
    pixdim = hdr["pixdim"]
    pixdim[pixdim == 0] = 1
    hdr["pixdim"] = pixdim
    block = hdr.binaryblock
    raw[: len(block)] = block
    return bytes(raw)


def cifti_path_loadable(path, out_dir):
    """Path to a CIFTI-2 file that nibabel >= 5.5 can load, for functions that only take paths
    (e.g. neuromaps.images.dlabel_to_gifti). Returns `path` itself if it loads; otherwise writes
    a copy with zero pixdim entries set to 1 into `out_dir` and returns that path."""
    import nibabel as nib
    from nibabel.spatialimages import HeaderDataError

    path = Path(path)
    try:
        nib.load(path)
        return path
    except HeaderDataError:
        out = Path(out_dir) / path.name
        out.write_bytes(_cifti_bytes_pixdim_fixed(path))
        nib.load(out)
        return out


def split_cifti(cifti, maps=None):
    """Split a dense CIFTI-2 file into NiSpace-format surface and volume images.

    NiSpace has no CIFTI support yet, so CIFTI maps are stored and parcellated as two parts:
    - cortex: one GIFTI per hemisphere on the CIFTI surface mesh (fsLR 32k for HCP 91k
      grayordinates); medial wall = 0
    - volume: all CIFTI volume structures (subcortex, cerebellum, brainstem) in one NIfTI on
      the CIFTI volume grid (MNI152NLin6Asym 2mm for HCP 91k grayordinates); voxels outside
      the CIFTI structures = 0
    Both background zeros are excluded by parcellate_data's default background_value="auto".
    Parcellate cortex parcellations on the surface part and subcortex parcellations on the
    volume part (parcellate_mapref with spaces={"cortex": [...], "subcortex": [...]}).

    Args:
        cifti : path or nib.Cifti2Image (dense, axis 1 = BrainModelAxis), e.g. dscalar.nii
        maps  : optional list of row names (axis 0) to extract; default all, in file order

    Returns: dict {row name: {"surface": (L GiftiImage, R GiftiImage), "volume": Nifti1Image}}
             ("volume" is None if the CIFTI has no volume structures)
    """
    import nibabel as nib

    img = _load_cifti(cifti) if not isinstance(cifti, nib.Cifti2Image) else cifti
    ax_maps, ax_bm = img.header.get_axis(0), img.header.get_axis(1)
    if not isinstance(ax_bm, nib.cifti2.BrainModelAxis):
        raise ValueError(f"CIFTI axis 1 is {type(ax_bm).__name__}, expected BrainModelAxis (dense CIFTI)")
    names = list(ax_maps.name) if hasattr(ax_maps, "name") else [str(i) for i in range(img.shape[0])]
    maps = names if maps is None else list(maps)
    missing = [m for m in maps if m not in names]
    if missing:
        raise ValueError(f"Maps not in CIFTI: {missing}")
    rows = [names.index(m) for m in maps]
    data = img.get_fdata(dtype=np.float32)[rows, :]

    # cortex: CIFTI vertex indices -> full-mesh arrays per hemisphere
    surf = {}
    for name, slc, model in ax_bm.iter_structures():
        if name in CIFTI_CORTEX:
            arr = np.zeros((len(maps), model.nvertices[name]), dtype=np.float32)
            arr[:, model.vertex] = data[:, slc]
            surf[CIFTI_CORTEX[name]] = arr
    if sorted(surf) != ["L", "R"]:
        raise ValueError(f"CIFTI must contain left and right cortex, found: {sorted(surf)}")

    # volume: all voxel brain models -> one array on the CIFTI volume grid
    vol_mask = ax_bm.volume_mask
    if vol_mask.any():
        vox = ax_bm.voxel[vol_mask]
        vol = np.zeros((len(maps), *ax_bm.volume_shape), dtype=np.float32)
        vol[:, vox[:, 0], vox[:, 1], vox[:, 2]] = data[:, vol_mask]

    out = {}
    for i, m in enumerate(maps):
        out[m] = {
            "surface": tuple(
                nib.GiftiImage(darrays=[nib.gifti.GiftiDataArray(data=surf[h][i])]) for h in ["L", "R"]
            ),
            "volume": nib.Nifti1Image(vol[i], ax_bm.affine) if vol_mask.any() else None,
        }
    return out


# --- Input stamps ---------------------------------------------------------------------------------
# Expensive outputs (parcellated tables, distance/spin matrices) are only recomputed when the
# content of their inputs changed. Each output records the hashes of its inputs in a committed
# inputs.json (reference/<dataset>/ or parcellation/<parc>/). Force recomputation with --force
# (workflows.py or a single script) or NISPACE_FORCE=all|<scope>[,<scope>...], where a scope is a
# dataset name, "distmat", or "spinmat".

WD = Path(__file__).resolve().parent.parent
_HASH_CACHE = {}


def content_hash(path):
    """sha256 of a file's content; .gz files are hashed decompressed (the gzip header holds a
    timestamp). Cached per run, so shared inputs are hashed once."""
    path = Path(path).resolve()
    if path not in _HASH_CACHE:
        h = hashlib.sha256()
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _HASH_CACHE[path] = h.hexdigest()
    return _HASH_CACHE[path]


def parc_files(wd, parc_name, space, labels=True):
    """Parcellation files of one space (image(s) and, optionally, label files), as used by
    load_parc / load_parc_labels."""
    base = Path(wd) / "parcellation" / parc_name / space
    if "mni" in space.lower():
        stems = [f"parc-{parc_name}_space-{space}"]
        exts = [".label.nii.gz"]
    else:
        stems = [f"parc-{parc_name}_space-{space}_hemi-{h}" for h in ("L", "R")]
        exts = [".label.gii.gz"]
    if labels:
        exts.append(".label.tsv")
    return [base / f"{stem}{ext}" for stem in stems for ext in exts]


def force_requested(scope):
    """True if recomputation is forced for this scope (dataset name, "distmat", "spinmat", "eigenmat")."""
    value = os.environ.get("NISPACE_FORCE", "")
    for arg in sys.argv[1:]:
        if arg == "--force":
            value = "all"
        elif arg.startswith("--force="):
            value = arg.split("=", 1)[1]
    scopes = {s.strip() for s in value.split(",") if s.strip()}
    return bool(scopes & {"1", "all", scope})


class InputStamps:
    """Input hashes of the outputs recorded in one inputs.json.

    Usage:
        stamps = InputStamps.for_dataset("mrna")
        stamp = stamps.check(parc, files=[...], params={...}, outputs=[tab_path])
        if stamp:                      # None = up to date
            ... compute and save ...
            stamps.write(parc, stamp)  # only after the outputs were saved
        stamps.summary()

    files: repo paths (named by their path relative to the repo). external: {name: path} for files
    outside the repo (logical names keep the key independent of where the drive is mounted).
    groups: {name: [paths]} for large file sets (e.g. all maps of a dataset), recorded as one
    combined hash to keep inputs.json small.
    params: JSON-serializable settings; bump a *_VERSION param when the computation changes.
    """

    def __init__(self, path, scope):
        self.path = Path(path)
        self.scope = scope
        self.force = force_requested(scope)
        self.n_computed = 0
        self.n_fresh = 0

    @classmethod
    def for_dataset(cls, dataset):
        return cls(WD / "reference" / dataset / "inputs.json", scope=dataset)

    @classmethod
    def for_parc(cls, parc_name, scope):
        return cls(WD / "parcellation" / parc_name / "inputs.json", scope=scope)

    def _load(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    @staticmethod
    def _named(files):
        if isinstance(files, dict):
            return {name: Path(p) for name, p in files.items()}
        named = {}
        for p in files:
            p = Path(p).resolve()
            if not p.is_relative_to(WD):
                raise ValueError(f"{p} is outside the repo; pass it as {{logical_name: path}}")
            named[p.relative_to(WD).as_posix()] = p
        return named

    def check(self, entry, files, params, outputs, external=None, groups=None):
        """Return the new stamp if the outputs must be (re)computed, else None."""
        named = {**self._named(files), **self._named(external or {})}
        inputs = {name: content_hash(p) for name, p in named.items()}
        for name, paths in (groups or {}).items():
            members = sorted(f"{Path(p).name}:{content_hash(p)}" for p in paths)
            inputs[name] = hashlib.sha256("\n".join(members).encode()).hexdigest()
        inputs = dict(sorted(inputs.items()))
        params = json.loads(json.dumps(params, sort_keys=True, default=str))
        key = hashlib.sha256(
            json.dumps({"inputs": inputs, "params": params}, sort_keys=True).encode()
        ).hexdigest()
        stamp = {"key": key, "inputs": inputs, "params": params, "script": Path(sys.argv[0]).name}

        old = self._load().get(entry)
        missing = [Path(o).name for o in outputs if not Path(o).exists()]
        if self.force:
            reason = "forced"
        elif missing:
            reason = f"output missing ({', '.join(missing)})"
        elif old is None:
            reason = "no stamp"
        elif old["key"] != key:
            changed = sorted(n for n in inputs.keys() | old["inputs"].keys()
                             if inputs.get(n) != old["inputs"].get(n))
            changed += sorted(f"param:{n}" for n in params.keys() | old["params"].keys()
                              if params.get(n) != old["params"].get(n))
            reason = "changed: " + ", ".join(changed[:5]) + (" ..." if len(changed) > 5 else "")
        else:
            self.n_fresh += 1
            print(f"  [{self.scope}/{entry}] up to date")
            return None
        self.n_computed += 1
        print(f"  [{self.scope}/{entry}] stale: {reason}")
        return stamp

    def write(self, entry, stamp):
        """Record a stamp (re-reads the file first; atomic replace)."""
        data = self._load()
        data[entry] = stamp
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(dict(sorted(data.items())), indent=1, sort_keys=True) + "\n")
        os.replace(tmp, self.path)

    def warn_orphans(self, valid_entries, prefix=""):
        """Warn about stamp entries (with the given prefix) that no longer have an output."""
        orphans = [e for e in self._load() if e.startswith(prefix) and e not in set(valid_entries)]
        if orphans:
            print(f"  WARNING [{self.scope}] stamps without a current parcellation/output: {orphans}")

    def summary(self):
        print(f"[inputs] {self.scope}: {self.n_computed} computed, {self.n_fresh} up to date"
              + (" (forced)" if self.force else ""))


def parcellate_mapref(wd, dataset, spaces, local_spaces=None):
    """Parcellate a map-based reference dataset across all parcellations.

    Args:
        wd      : repo root (Path)
        dataset : name matching a reference/<dataset>/ref.yaml (e.g. "pet")
        spaces  : ordered list of space keys. An "Original"-suffixed key means
                  "filter maps by this tag but load/parcellate in the base space."
                  Later entries overwrite earlier ones for maps present in both.
                  Alternatively a dict {parc level: list of space keys}, e.g.
                  {"cortex": ["fsLR"], "subcortex": ["MNI152NLin6Asym"]} for CIFTI-derived
                  maps (see split_cifti): each parcellation is then only parcellated in the
                  spaces of its parc.yaml level.
        local_spaces : optional dict {space: directory} for spaces that are parcellated but
                  not distributed (not in ref.yaml): all ref.yaml maps are read from
                  <directory>/<map>/<map>_space-<space>_*. E.g. hcptask subcortical CIFTI
                  volumes, which are not shipped as images because they lack the cortex.

    Saves: reference/<dataset>/tab/dset-<dataset>_parc-<PARC>.csv.gz
    Raises: ValueError on missing maps, wrong output shape, or all-NaN map rows.
    """
    from nispace.io import parcellate_data

    wd = Path(wd)
    ref_yaml_path = wd / "reference" / dataset / "ref.yaml"
    with open(ref_yaml_path) as f:
        ref_cfg = yaml.safe_load(f)
    yaml_maps = ref_cfg.get("maps", {})
    cx_only = ref_cfg.get("cortex_only", False)

    PARCS, PARCS_CX, PARCS_SC = load_parc_lists(wd)
    parc_names = PARCS_CX if cx_only else PARCS

    # spaces per parcellation
    if isinstance(spaces, dict):
        parc_level = {p: "cortex" for p in PARCS_CX} | {p: "subcortex" for p in PARCS_SC}
        missing = [p for p in parc_names if parc_level.get(p) not in spaces]
        if missing:
            raise ValueError(
                f"[{dataset}] no spaces given for the level of parcellation(s) {missing}: "
                f"levels {[parc_level.get(p) for p in missing]}, spaces {spaces}"
            )
        parc_spaces = {p: spaces[parc_level[p]] for p in parc_names}
        spaces = list(dict.fromkeys(s for s_list in spaces.values() for s in s_list))
    else:
        parc_spaces = {p: spaces for p in parc_names}

    def _is_private(entry):
        if not isinstance(entry, dict):
            return False  # "auto"
        if "host" in entry:
            return "private" in str(entry["host"])
        if "L" in entry:
            return "private" in str(entry["L"].get("host", ""))
        if "R" in entry:
            return "private" in str(entry["R"].get("host", ""))
        return False

    local_spaces = {s: Path(d) for s, d in (local_spaces or {}).items()}

    def _fetch_paths(maps, space):
        map_dir = local_spaces.get(space, wd / "reference" / dataset / "map")
        paths = []
        for m in maps:
            fp = sorted((map_dir / m).glob(f"{m}_space-{space}_*"))
            if not fp:
                fp = sorted((map_dir / m).glob(f"{m}_space-{space}.*"))
            if not fp:
                raise ValueError(f"No map found for {m} in space {space}")
            elif len(fp) == 1:
                fp = fp[0]
            elif len(fp) == 2:
                fp = tuple(fp)
            else:
                raise ValueError(f"More than two maps found for {m} in {space}: {fp}")
            paths.append(fp)
        return paths

    # collect available (non-private) maps per filter_space
    ref_maps = {}
    for space in spaces:
        maps_in_space = []
        for m, m_spaces in yaml_maps.items():
            if not isinstance(m_spaces, dict):
                continue
            if space in local_spaces:
                # local, non-distributed space: all maps that are public in any listed space
                if not all(_is_private(e) for e in m_spaces.values()):
                    maps_in_space.append(m)
                continue
            if space not in m_spaces:
                continue
            if not _is_private(m_spaces[space]):
                maps_in_space.append(m)
        if maps_in_space:
            ref_maps[space] = maps_in_space

    # unique maps across all filter_spaces (preserve yaml order)
    ref_maps_avail_all = [
        m for m in yaml_maps
        if any(m in v for v in ref_maps.values())
    ]
    print(f"[{dataset}] cx_only={cx_only} | {len(parc_names)} parcellations")
    for space, maps in ref_maps.items():
        print(f"  {space}: {len(maps)} maps")
    print(f"  → {len(ref_maps_avail_all)} unique maps total")
    if not ref_maps_avail_all:
        raise ValueError(
            f"[{dataset}] No non-private maps found for spaces {spaces}. "
            "Check ref.yaml and that map files exist."
        )

    # map paths per filter_space (independent of the parcellation)
    ref_paths_all = {
        space: _fetch_paths(maps, space.replace("Original", "")) for space, maps in ref_maps.items()
    }

    stamps = InputStamps.for_dataset(dataset)
    stamps.warn_orphans(parc_names)

    from tqdm.auto import tqdm
    for parc_name in tqdm(parc_names, desc=f"parcellate [{dataset}]"):
        tab_path = wd / "reference" / dataset / "tab" / f"dset-{dataset}_parc-{parc_name}.csv.gz"
        stamp_files, stamp_groups = parc_files(wd, parc_name, "MNI152NLin6Asym"), {}
        for space in parc_spaces[parc_name]:
            parc_space = space.replace("Original", "")
            if space in ref_paths_all and (wd / "parcellation" / parc_name / parc_space).exists():
                stamp_files += parc_files(wd, parc_name, parc_space)
                stamp_groups[f"maps/{space}"] = [
                    f for fp in ref_paths_all[space] for f in ((fp,) if isinstance(fp, Path) else fp)
                ]
        stamp = stamps.check(
            parc_name,
            files=list(dict.fromkeys(stamp_files)),
            groups=stamp_groups,
            params={"version": MAPREF_TAB_VERSION, "spaces": parc_spaces[parc_name],
                    "cortex_only": cx_only, "kwargs": DATASET_PARCELLATE_KWARGS[dataset]},
            outputs=[tab_path],
        )
        if stamp is None:
            continue

        labels = load_parc_labels(wd, parc_name, "MNI152NLin6Asym")
        ref_maps_df = pd.DataFrame(
            index=pd.Index(list(ref_maps_avail_all), name="map"),
            columns=labels,
        )

        passes_run = 0
        for space in parc_spaces[parc_name]:
            filter_space = space
            parc_space = space.replace("Original", "")
            if filter_space not in ref_maps:
                print(f"  [{parc_name}] skip {filter_space}: no non-private maps")
                continue
            parc_dir = wd / "parcellation" / parc_name / parc_space
            if not parc_dir.exists():
                print(f"  [{parc_name}] skip {parc_space}: parcellation dir not found")
                continue
            ref_maps_avail = ref_maps[filter_space]
            passes_run += 1

            parc = load_parc(wd, parc_name, parc_space)
            ref_paths = ref_paths_all[filter_space]

            # parcel table (value -> name): parcels without voxels/vertices give NaN columns.
            # Names must be identical (incl. order) across spaces
            table = load_parc_table(wd, parc_name, parc_space)
            if not np.array_equal(table["name"].to_numpy(dtype=str), labels):
                raise ValueError(
                    f"[{dataset}/{parc_name}] labels in {parc_space} differ from MNI152NLin6Asym labels"
                )

            # bilateral: MNI space, or all surface maps have two hemispheres
            if ("MNI152" in parc_space) or (
                "MNI152" not in parc_space and all(len(fp) == 2 for fp in ref_paths)
            ):
                parc_list   = [parc]
                labels_list = [table]
                hemi_list   = [None]
                paths_list  = [ref_paths]
                avail_list  = [ref_maps_avail]
            # mixed: some surface maps are single-hemisphere
            else:
                parc_list   = [parc, parc[0], parc[1]]
                labels_list = [
                    table,
                    table[table["name"].str.contains("hemi-L")].reset_index(drop=True),
                    table[table["name"].str.contains("hemi-R")].reset_index(drop=True),
                ]
                hemi_list  = [None, "L", "R"]
                paths_list = [
                    [fp for fp in ref_paths if len(fp) == 2],
                    [fp for fp in ref_paths if len(fp) == 1 and "hemi-L" in fp[0].name],
                    [fp for fp in ref_paths if len(fp) == 1 and "hemi-R" in fp[0].name],
                ]
                avail_list = [
                    [fp[0].parent.name for fp in paths_list[0]],
                    [fp[0].parent.name for fp in paths_list[1]],
                    [fp[0].parent.name for fp in paths_list[2]],
                ]

            maps_assigned = 0
            for p, p_l, p_h, r_p, r_m_a in zip(
                parc_list, labels_list, hemi_list, paths_list, avail_list
            ):
                if not r_p:
                    continue
                tab = parcellate_data(
                    parcellation=p,
                    parc_hemi=p_h,
                    parc_labels=p_l,
                    parc_space=parc_space,
                    data=r_p,
                    data_labels=r_m_a,
                    data_space=parc_space,
                    n_proc=N_JOBS,
                    dtype=np.float32,
                    **DATASET_PARCELLATE_KWARGS[dataset],
                )
                # check parcellate_data did not silently drop maps
                if len(tab) != len(r_m_a):
                    raise ValueError(
                        f"[{dataset}/{parc_name}/{parc_space}"
                        f"{'/' + p_h if p_h else ''}] "
                        f"parcellate_data returned {len(tab)} rows, "
                        f"expected {len(r_m_a)}"
                    )
                ref_maps_df.loc[r_m_a, tab.columns] = tab
                maps_assigned += len(r_m_a)

            print(
                f"  [{parc_name}] {parc_space} ({filter_space}): "
                f"{maps_assigned} map(s) assigned"
            )

        # --- per-parcellation validation ---

        if passes_run == 0:
            raise ValueError(
                f"[{dataset}/{parc_name}] No parcellation pass ran. "
                f"Check that at least one of {parc_spaces[parc_name]} has a matching parcellation dir."
            )

        if len(ref_maps_df) != len(ref_maps_avail_all):
            raise ValueError(
                f"[{dataset}/{parc_name}] row count mismatch: "
                f"expected {len(ref_maps_avail_all)}, got {len(ref_maps_df)}"
            )

        # all-NaN rows = map produced no data at all (always an error)
        nan_rows = ref_maps_df.index[ref_maps_df.isna().all(axis=1)].tolist()
        if nan_rows:
            raise ValueError(
                f"[{dataset}/{parc_name}] {len(nan_rows)} map(s) are entirely NaN "
                f"(parcellation produced no data): "
                + ", ".join(nan_rows[:5])
                + ("..." if len(nan_rows) > 5 else "")
            )

        # all-NaN columns = parcel has no data for any map (warning only — can be
        # legitimate for background parcels or cortex parcels in mixed-space datasets)
        nan_cols = ref_maps_df.columns[ref_maps_df.isna().all(axis=0)].tolist()
        if nan_cols:
            print(
                f"  WARNING [{parc_name}] {len(nan_cols)} parcel(s) all-NaN: "
                + str(nan_cols[:3])
                + ("..." if len(nan_cols) > 3 else "")
            )

        n_filled = int((~ref_maps_df.isna().all(axis=1)).sum())
        print(
            f"  [{parc_name}] {n_filled}/{len(ref_maps_avail_all)} maps filled | "
            f"{len(nan_cols)} all-NaN parcels | shape {ref_maps_df.shape}"
        )

        tab_path.parent.mkdir(parents=True, exist_ok=True)
        save_csv_gz(ref_maps_df, tab_path)
        stamps.write(parc_name, stamp)

    stamps.summary()


# Bump when parcellate_mapref's computation changes (invalidates all map-based dataset tables)
MAPREF_TAB_VERSION = 1

# Parcellate kwargs per dataset.
# Used with parcellate_data (prep3_0) or Parcellater.transform (prep3_3, prep3_5) --
# both now take the same param names (background_value/report_background_parcels),
# unified 2026-07-20 (was background_value+ignore_background_data, and
# drop_background_parcels at the parcellate_data layer vs background_parcels_to_nan
# at the Parcellater layer -- both differences are gone now).
DATASET_PARCELLATE_KWARGS = {
    "pet":            dict(background_value="auto", report_background_parcels=True,  min_num_valid_datapoints=5,    min_fraction_valid_datapoints=0.3),
    "cortexfeatures": dict(background_value="auto", report_background_parcels=True,  min_num_valid_datapoints=5,    min_fraction_valid_datapoints=0.3),
    "bigbrain":       dict(background_value="auto", report_background_parcels=True,  min_num_valid_datapoints=5,    min_fraction_valid_datapoints=0.3),
    "rsn":            dict(background_value=False,  report_background_parcels=False, min_num_valid_datapoints=None, min_fraction_valid_datapoints=None),
    "rsn17":          dict(background_value=False,  report_background_parcels=False, min_num_valid_datapoints=None, min_fraction_valid_datapoints=None),
    "tpm":            dict(background_value="auto", report_background_parcels=True,  min_num_valid_datapoints=None, min_fraction_valid_datapoints=None),
    "mitobrain":      dict(background_value="auto", report_background_parcels=True,  min_num_valid_datapoints=5,    min_fraction_valid_datapoints=0.3),
    "celltypes-pak2024": dict(background_value="auto", report_background_parcels=True,  min_num_valid_datapoints=5,    min_fraction_valid_datapoints=0.3),
    "mabaseline":     dict(background_value="auto", report_background_parcels=True,  min_num_valid_datapoints=None, min_fraction_valid_datapoints=None),
    "neurosynth":     dict(background_value=False,  report_background_parcels=False, min_num_valid_datapoints=None, min_fraction_valid_datapoints=None),
    "grf":            dict(background_value=False,  report_background_parcels=False, min_num_valid_datapoints=None, min_fraction_valid_datapoints=None),
    "hcptask":        dict(background_value="auto", report_background_parcels=True,  min_num_valid_datapoints=5,    min_fraction_valid_datapoints=0.3),
}
