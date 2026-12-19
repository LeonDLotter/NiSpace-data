# %% Init
"""Eigenstrapping parcel operators (NiSpace method "eigenstrapping") of all cortical surface
parcellations: one file per parcellation and space, parc-<name>_space-<space>.eigen.npz
(both hemispheres; datalib key "eigenmat"), with 1024 modes (float32). NiSpace slices smaller
numbers of modes from it (the basis has the prefix property).

Built with NiSpace's own function (nispace.nulls.generate_eigen_mat). Cross-check per file:
null maps from the stored operators = neuromodes' vertex-level eigenstrap (same basis, same
rotations), averaged to parcels.
"""

from pathlib import Path
import numpy as np
from neuromaps import images

wd = Path(__file__).parent.parent
print(f"Working dir: {wd}")

from nispace.nulls import generate_eigen_mat
from nispace.stats import eigenmodes as em
from neuromodes.nulls import eigenstrap

# local utils
import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils import load_parc_lists, parc_files, label_table_paths, InputStamps
import pandas as pd

N_MODES = 1024          # 32 groups; >= 2 x parcels per hemisphere for all library parcellations
SEED = 42               # cross-check only
N_CHECK_NULLS = 5
SPACES = ("fsLR", "fsaverage")

PARCS, _, _ = load_parc_lists(wd)
print("PARCS:", PARCS)


def hemi_tables(parc, space):
    """{hemi: (parcel values, labels)} from the label tables (NiSpace's data order)."""
    out = {}
    for h, p in zip("LR", label_table_paths(wd, parc, space)):
        t = pd.read_csv(p, sep="\t", dtype={"name": str})
        out[h] = (t["index"].to_numpy(dtype=np.int64), t["name"].tolist())
    return out


def neuromodes_check(eigen_mat, space, hemi, rng):
    """Max abs. difference between stored-operator nulls and neuromodes' vertex-level nulls,
    relative to the null SD."""
    d = eigen_mat.hemis[hemi]
    b = em.sphere_basis(space, eigen_mat.density, hemi, N_MODES)
    vl, pv = d["vertex_labels"], d["parcel_values"]
    has = np.isin(pv, vl)
    x = rng.standard_normal(len(pv))
    # vertex map: parcels on their vertices, rest filled smoothly (= NiSpace's U)
    known = vl > 0
    pos = {p: j for j, p in enumerate(pv)}
    xv = np.full(len(vl), np.nan)
    xv[known] = x[[pos[v] for v in vl[known]]]
    xv = em.smooth_fill(b.stiffness, xv, known)
    ref = eigenstrap(xv, b.modes, b.eigenvalues, n_nulls=N_CHECK_NULLS, mass=b.weights,
                     seed=SEED, checks=False)                      # (vertices, nulls)
    areas = np.asarray(b.weights.sum(axis=1)).ravel()
    ref = np.stack([areas[vl == p] @ ref[vl == p] / areas[vl == p].sum() for p in pv[has]])
    A, B = d["A"].astype(np.float64), d["B"].astype(np.float64)
    rots = em.random_rotations(em.null_seeds(SEED, N_CHECK_NULLS), N_MODES)
    mine = em._rotated_nulls(A, B, x[:, None], rots)[:, :, 0].T[has]   # (parcels, nulls)
    return np.abs(mine - ref).max() / ref.std()


# %% Generate operators

n_computed, n_fresh = 0, 0
rng = np.random.default_rng(SEED)
for space in SPACES:           # space outer: the sphere basis is cached per space and hemisphere
    for parc in PARCS:
        space_dir = wd / "parcellation" / parc / space
        if not (space_dir / f"parc-{parc}_space-{space}_hemi-L.label.gii.gz").exists():
            continue
        print(f"\n{'='*60}\n{parc} / {space}")

        out_path = space_dir / f"parc-{parc}_space-{space}.eigen.npz"
        stamps = InputStamps.for_parc(parc, scope="eigenmat")
        # labels are stored in the file (label check at load), so label tables are inputs
        stamp = stamps.check(
            f"{space}/eigen",
            files=parc_files(wd, parc, space, labels=True),
            params={"version": em.EIGENMAT_VERSION, "n_modes": N_MODES, "dtype": "float32"},
            outputs=[out_path],
        )
        if stamp is None:
            n_fresh += 1
            continue
        n_computed += 1

        parc_img = tuple(images.load_gifti(space_dir / f"parc-{parc}_space-{space}_hemi-{h}.label.gii.gz")
                         for h in "LR")
        tables = hemi_tables(parc, space)
        eigen_mat = generate_eigen_mat(
            parc_img, space, n_modes=N_MODES,
            parcel_values={h: v for h, (v, _) in tables.items()},
            labels={h: lab for h, (_, lab) in tables.items()},
        )
        eigen_mat.save(out_path)

        back = em.EigenMat.load(out_path)
        assert back.n_modes == N_MODES
        back.check({h: lab for h, (_, lab) in tables.items()},
                   vertex_labels={h: img.agg_data() for h, img in zip("LR", parc_img)})
        for h in "LR":
            P = len(tables[h][0])
            assert back.hemis[h]["A"].shape == (N_MODES, P) and back.hemis[h]["B"].shape == (P, N_MODES)
            err = neuromodes_check(back, space, h, rng)
            print(f"  hemi-{h}: {P} parcels; neuromodes check: max |diff| / SD = {err:.1e}")
            assert err < 1e-3, f"neuromodes cross-check failed ({err:.1e})"

        stamps.write(f"{space}/eigen", stamp)
        print(f"  saved {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)")

print(f"\n[inputs] eigenmat: {n_computed} computed, {n_fresh} up to date")
print("Done.")

# %%
