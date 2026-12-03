"""Compatibility patches for abagen 0.1.3 (PyPI, 2021; unmaintained since 2023).

Import this module BEFORE `import abagen`, and call `apply()` again inside functions that
run in joblib/loky workers (worker processes do not inherit the parent's patches).
`apply()` is idempotent and only patches what the installed versions need.

Checked 2026-12-03 on Python 3.12 (pandas 2.3.3 and 3.1.2, numpy 2.5.5, scipy 1.18.1):
with these patches, abagen 0.1.3 gives bit-identical parcel tables and gene stabilities to
abagen master (dc4a007) on the same library versions.

| # | Breaks with        | Affects             | Patch                                         |
|---|--------------------|---------------------|-----------------------------------------------|
| 1 | setuptools >= 81   | 0.1.3 and master    | `pkg_resources.resource_filename` shim        |
| 2 | pandas >= 2.0      | 0.1.3 (master fixed)| `DataFrame.append` -> `pd.concat`             |
| 3 | pandas >= 2.0      | 0.1.3 (master fixed)| `DataFrame.set_axis(inplace=...)` dropped     |
| 4 | numpy >= 2.5       | 0.1.3 and master    | `np.row_stack` -> `np.vstack`                 |
| 5 | numpy >= 2.5       | 0.1.3 and master    | `AtlasTree._assign_sample` returns a scalar   |
| 6 | pandas >= 3.0      | 0.1.3 and master    | `probes_._groupby_structure_id` without axis=1|

Not patched, because the defaults used here never reach it: `probes_._max_idx` (pandas 2
`idxmax` on non-numeric columns; only for probe_selection="max_intensity" etc.).

Note: gene stability (`keep_stable_genes(rank=True)`) can differ by ~1e-3 between library
versions. Two donors have many exactly tied values (lr_mirror="bidirectional"), and float
noise of ~1e-15 breaks those ties differently when ranking. This is not caused by abagen
versions or by these patches.
"""

import sys
import types

import numpy as np
import pandas as pd

_ABAGEN_PATCHED = False


def _patch_pkg_resources():
    # 1. setuptools >= 81 no longer ships pkg_resources; abagen only uses resource_filename
    try:
        import pkg_resources  # noqa: F401
        return
    except ImportError:
        pass
    from importlib.resources import files

    def resource_filename(package, resource):
        return str(files(package).joinpath(resource))

    mod = types.ModuleType("pkg_resources")
    mod.resource_filename = resource_filename
    sys.modules["pkg_resources"] = mod


def _patch_pandas_numpy():
    # 2. pandas 2 removed DataFrame.append
    if not hasattr(pd.DataFrame, "append"):
        def _append(self, other, axis=0, **kwargs):
            return pd.concat([self, other], axis=axis, **kwargs)
        pd.DataFrame.append = _append

    # 3. pandas 2 removed the `inplace` argument of set_axis
    if not getattr(pd.DataFrame.set_axis, "_abagen_compat", False):
        _set_axis = pd.DataFrame.set_axis

        def _set_axis_compat(self, *args, inplace=False, **kwargs):
            return _set_axis(self, *args, **kwargs)
        _set_axis_compat._abagen_compat = True
        pd.DataFrame.set_axis = _set_axis_compat

    # 4. numpy 2.5 removed row_stack
    if not hasattr(np, "row_stack"):
        np.row_stack = np.vstack


def _patch_abagen():
    global _ABAGEN_PATCHED
    if _ABAGEN_PATCHED:
        return
    from abagen import io as abagen_io
    from abagen import matching, probes_

    # 5. tied parcels: closest_centroid returns a 1-element array, which numpy 2.5 no
    # longer converts to a scalar on item assignment
    _assign = matching.AtlasTree._assign_sample

    def _assign_sample(self, possible, sample):
        return np.asarray(_assign(self, possible, sample)).item()
    matching.AtlasTree._assign_sample = _assign_sample

    # 6. pandas 3 removed groupby(axis=1)
    def _groupby_structure_id(microarray, annotation):
        sid = abagen_io.read_annotation(annotation)["structure_id"]
        return abagen_io.read_microarray(microarray).T.groupby(sid).mean().T
    probes_._groupby_structure_id = _groupby_structure_id

    _ABAGEN_PATCHED = True


def apply():
    """Apply all patches (idempotent). Safe to call before or after importing abagen."""
    _patch_pkg_resources()
    _patch_pandas_numpy()
    _patch_abagen()


# patches 1-4 must exist before abagen is imported
_patch_pkg_resources()
_patch_pandas_numpy()
