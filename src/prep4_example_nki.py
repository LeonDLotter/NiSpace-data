# %% Init
# EXAMPLE: NKI-ROCKLAND ------------------------------------------------------------------------
# Real subject-level data of adults from the NKI-Rockland Sample, as processed and quality
# controlled by Reproducible Brain Charts (RBC, https://github.com/ReproBrainChart).
# One example per measure (nki-thickness, nki-reho, nki-alff, nki-gc, nki-dc), same subjects and
# info table. GC (global correlation) and DC (degree centrality) are computed here from RBC's parcel
# correlation matrices, cortex only.
#
# Subjects: T1 QC "Pass", usable resting-state scan (acq-645, motion_exclude 0), age >= 18, first
# usable session, complete data in all measures.
# Info columns "subset_strict" (100 women, 100 men) and "subset_liberal" (200 women, 200 men,
# includes subset_strict): True for subsets that pass QC cutoffs, matched on age, BMI and QC.
#
# RBC files are git-annex symlinks: the raw GitHub URL returns the annex key, the content is on a
# public S3 bucket. Repositories are pinned to a commit (COMMITS), and each S3 download is checked
# against the size and checksum in its key. Downloads (ca. 110 MB) stay in downloads/nki (git-ignored),
# in one folder per repository and commit: delete them at any time.

import hashlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from io import StringIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

wd = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
from utils import load_parc_labels, save_csv_gz

PARC = "Schaefer200Parcels7Networks"
URL_GIT = "https://raw.githubusercontent.com/ReproBrainChart/{repo}/{commit}/{path}"
URL_S3 = "https://s3.amazonaws.com/fcp-indi/data/Projects/RBC/{repo}/{key}"
COMMITS = {  # main branches on 2026-12-16
    "NKI_BIDS": "bab51ce24b6b823a847dc1f9578f725d8161d789",
    "NKI_XCP-D": "dabe80702e5f280d7e41ee9d8648026dba87f514",
    "NKI_FreeSurfer-Post": "0de973d0f332b15a9de30bf354b4d4ed65225f47",
}
CACHE = {repo: wd / "downloads" / "nki" / f"{repo}_{commit[:7]}" for repo, commit in COMMITS.items()}

DC_MIN_R = 0.25

# QC cutoffs and size per sex of the subsets; similarity: Spearman correlation with the median map.
# RBC already excluded subjects with high motion: max. mean_fd is 0.277, so 0.3 excludes nobody.
# GC and DC have no similarity cutoff: single-subject maps are noisier (median 0.78 and 0.63).
SUBSETS = {
    "subset_strict": dict(n=100, mean_fd=0.15, euler=-80, fd_dvars_correlation=0.2,
                          similarity={"thickness": 0.7, "reho": 0.7, "alff": 0.5}),
    "subset_liberal": dict(n=200, mean_fd=0.3, euler=-100, fd_dvars_correlation=0.4,
                           similarity={"thickness": 0.5, "reho": 0.5, "alff": 0.5}),
}
QC = ["mean_fd", "max_relative_rms", "fd_dvars_correlation", "euler"]


def download(url):
    for attempt in range(4):
        try:
            return urlopen(url, timeout=60).read()
        except HTTPError as e:
            if e.code == 404 or attempt == 3:
                raise
        except (OSError, HTTPException):  # connection problem or incomplete download
            if attempt == 3:
                raise
        time.sleep(2 ** attempt)


def check_key(content, key):
    """Compare content with a git-annex key, e.g. SHA256E-s8907--4f8eaa1c....tsv"""
    algorithm, size, digest = re.match(r"(SHA256|MD5)E?-s(\d+)--([0-9a-f]+)", key).groups()
    if len(content) != int(size) or hashlib.new(algorithm.lower(), content).hexdigest() != digest:
        raise ValueError(f"Size or checksum does not match: {key}")


def write_cache(local, write):
    """write(path) to a temporary file first: an interrupted run leaves no incomplete file."""
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_name("tmp_" + local.name)
    write(tmp)
    tmp.replace(local)


def fetch(repo, path, annexed=True, cache=True):
    """Text of an RBC file, cached. None if the file does not exist in the repository."""
    local = CACHE[repo] / path
    if local.exists():
        return local.read_text()
    try:
        content = download(URL_GIT.format(repo=repo, commit=COMMITS[repo], path=path))
    except HTTPError as e:
        if e.code == 404:
            return None
        raise
    if annexed:
        key = content.decode().strip().split("/")[-1]
        content = download(URL_S3.format(repo=repo, key=key))  # raises if missing on S3
        check_key(content, key)
    if cache:
        write_cache(local, lambda p: p.write_bytes(content))
    return content.decode()


def fetch_table(repo, path, **kwargs):
    text = fetch(repo, path, **kwargs)
    return None if text is None else pd.read_csv(StringIO(text), sep="\t")


def fetch_fc(sub, ses):
    """Cortical 200 x 200 correlation matrix. Only its upper triangle is cached (text: 1.3 MB)."""
    local = CACHE["NKI_XCP-D"] / "fc_Schaefer200" / f"{sub}.npy"
    iu = np.triu_indices(200, 1)
    if not local.exists():
        path = (f"{sub}/ses-{ses}/func/{sub}_ses-{ses}_task-rest_acq-645_space-fsLR_"
                f"seg-4S256Parcels_stat-pearsoncorrelation_relmat.tsv")
        text = fetch("NKI_XCP-D", path, cache=False)
        tab = pd.read_csv(StringIO(text), sep="\t", index_col=0)
        to_labels(tab.columns[:200], f"{sub}, FC columns")
        to_labels(tab.index[:200], f"{sub}, FC rows")
        write_cache(local, lambda p: np.save(p, tab.iloc[:200, :200].values.astype(np.float32)[iu]))
    fc = np.zeros((200, 200))
    fc[iu] = np.load(local)
    return fc + fc.T


# %% Subjects: usable adults

def with_ids(df, sub, ses):
    df["sub"] = df[sub].astype(str).str.replace("sub-", "")
    df["ses"] = df[ses].astype(str).str.replace("ses-", "")
    return df

pheno = with_ids(fetch_table("NKI_BIDS", "study-NKI_desc-participants.tsv", annexed=False),
                 "participant_id", "session_id")
t1 = with_ids(fetch_table("NKI_XCP-D", "study-NKI_desc-T1_qc.tsv", annexed=False),
              "participant_id", "session_id")
func = with_ids(fetch_table("NKI_XCP-D", "study-NKI_desc-func_qc.tsv", annexed=False), "sub", "ses")

t1 = t1[t1["qc_determination"] == "Pass"]
func = func[(func["task"] == "rest") & (func["acq"].astype(str) == "645")
            & (func["motion_exclude"].astype(float) == 0)]
func = func.rename(columns={"fd_dvars_correlation_final": "fd_dvars_correlation"})
info = (
    pheno[pheno["age"] >= 18]
    .merge(t1[["sub", "ses", "euler"]], on=["sub", "ses"], validate="1:1")
    .merge(func[["sub", "ses", "mean_fd", "max_relative_rms", "fd_dvars_correlation"]],
           on=["sub", "ses"], validate="1:1")
    .drop_duplicates("sub")
    .rename(columns={"participant_education": "education", "ses": "session"})
)
info.index = pd.Index("sub-" + info["sub"], name="subject")
info = info[["session", "age", "sex", "handedness", "bmi", "education"] + QC].sort_index()
print(f"Usable adults: {len(info)}")

# %% Data: parcel tables, columns renamed to NiSpace labels

# RBC uses another release of the Schaefer atlas than NiSpace: same 200 parcels in the same order, but
# some have other names (e.g. Default_Par_1 vs. Default_Temp_6), and borders differ slightly (fsLR
# resampling). Checked against NKI_XCP-D/atlases/atlas-4S256Parcels (fsLR 91k): each parcel overlaps
# most with the one at the same position (Dice >= 0.75). Hence matched by position; hemisphere and
# network of every parcel, and an identical RBC parcel order in all tables, are verified.
labels = load_parc_labels(wd, PARC, "fsLR")
hemi_net = [re.match(r"hemi-([LR])_div-([A-Za-z]+)_", l).groups() for l in labels]
rbc_names = None

def to_labels(names, where):
    global rbc_names
    names = [n.replace("7Networks_", "") for n in names]
    if rbc_names is None:
        if [re.match(r"([LR])H_([A-Za-z]+)_", n).groups() for n in names] != hemi_net:
            raise ValueError(f"{where}: parcels do not match {PARC}")
        rbc_names = names
    if names != rbc_names:
        raise ValueError(f"{where}: unexpected parcel names or order")
    return labels

def load_subject(sub):
    ses = info.loc[sub, "session"]
    out = {}
    tab = fetch_table("NKI_FreeSurfer-Post",
                      f"{sub}/{sub}_ses-{ses}_seg-Schaefer2018200Parcels7Networks_surfacestats.tsv")
    if tab is not None:
        tab = tab[~tab["structname"].str.startswith("Background")]
        out["thickness"] = pd.Series(tab["thickavg"].values, to_labels(tab["structname"], f"{sub}, thickness"))
    for stat in ("reho", "alff"):
        tab = fetch_table("NKI_XCP-D", f"{sub}/ses-{ses}/func/{sub}_ses-{ses}_task-rest_acq-645_"
                                       f"space-fsLR_seg-4S256Parcels_stat-{stat}_bold.tsv")
        if tab is not None:
            # 4S atlas: Schaefer cortex (numbered parcels) + 56 subcortical parcels
            tab = tab.loc[0, [c for c in tab.columns if re.fullmatch(r"[LR]H_\w+_\d+", c)]]
            out[stat] = pd.Series(tab.values.astype(float), to_labels(tab.index, f"{sub}, {stat}"))
    fc = fetch_fc(sub, ses)
    # GC: mean Fisher-z correlation with all other parcels. After global signal regression, about half
    # of the correlations are negative: GC is centred near 0 and only meaningful as a relative map.
    # DC: number of parcels correlated with r > DC_MIN_R. NaN if any parcel has no signal.
    out["gc"] = pd.Series(np.arctanh(np.clip(fc, -0.9999, 0.9999)).sum(0) / 199, labels)
    out["dc"] = pd.Series(np.where(np.isnan(fc).any(), np.nan, (fc > DC_MIN_R).sum(0)), labels)
    # eTIV (mm3) and Euler number etc. are in the FreeSurfer QC table
    qc = fetch_table("NKI_FreeSurfer-Post", f"{sub}/{sub}_ses-{ses}_desc-FreeSurfer_qc.tsv")
    out["etiv"] = float(qc["estimatedtotalintracranialvol_etiv"].iloc[0])
    return out

with ThreadPoolExecutor(16) as pool:
    loaded = dict(zip(info.index, pool.map(load_subject, info.index)))

data = {}
info["etiv"] = pd.Series({s: d["etiv"] for s, d in loaded.items()})
for measure in ("thickness", "reho", "alff", "gc", "dc"):
    rows = {s: d[measure] for s, d in loaded.items() if measure in d}
    tab = pd.DataFrame(rows).T[labels]
    ok = np.isfinite(tab) if measure in ("gc", "dc") else np.isfinite(tab) & (tab > 0)
    bad = ~ok.all(axis=1)
    print(f"{measure}: {len(tab)} subjects with a table, {bad.sum()} with missing or zero parcels")
    data[measure] = tab[~bad]

complete = info.index[np.all([info.index.isin(t.index) for t in data.values()], axis=0)]
info = info.loc[complete]
print(f"Complete in all measures: {len(info)}")

# Similarity of each map to the median map (Spearman): finds artifacts that motion and Euler number
# miss, e.g. sub-A00077622 (ALFF -0.01, ReHo 0.42)
for measure, tab in data.items():
    info[f"similarity_{measure}"] = tab.loc[info.index].T.corrwith(
        tab.loc[info.index].median(), method="spearman")

# %% Subsets
# Men (the smaller pool): best QC. Women: matched to them on age, BMI and QC (optimal 1:1
# assignment). Euler number: closer to 0 = better T1 surface quality.
# eTIV is not matched (women - men: d = -1.3; matching would select atypical men and women): use it
# as a covariate.

features = info[["age", "bmi"] + QC].assign(max_relative_rms=np.log(info["max_relative_rms"]))
badness = features[QC].assign(euler=-features["euler"]).rank(pct=True).mean(axis=1)
features = (features - features.mean()) / features.std()
selected = pd.Index([])  # subjects of the stricter subset(s) stay in

for name, cut in SUBSETS.items():
    passed = ((info["mean_fd"] < cut["mean_fd"]) & (info["euler"] > cut["euler"])
              & (info["fd_dvars_correlation"] < cut["fd_dvars_correlation"])
              & np.all([info[f"similarity_{m}"] > v for m, v in cut["similarity"].items()], axis=0))
    if not passed[selected].all():
        raise ValueError(f"{name} does not include the stricter subset")
    print(f"\n{name}, passing QC: {info.loc[passed, 'sex'].value_counts().to_dict()}")
    n_new = cut["n"] - len(selected) // 2
    pool = info.index[passed].difference(selected)
    men, women = (pool[info.loc[pool, "sex"] == s] for s in ("Male", "Female"))
    if min(len(men), len(women)) < n_new:
        raise ValueError(f"Not enough subjects for {name}")
    men = badness[men].nsmallest(n_new).index
    dist = ((features.loc[men].values[:, None] - features.loc[women].values[None]) ** 2).sum(-1)
    women = women[linear_sum_assignment(dist)[1]]
    selected = selected.union(men).union(women)
    info[name] = info.index.isin(selected)

    sub = info[info[name]]
    print(sub["sex"].value_counts().to_dict())
    cols = ["age", "bmi", "etiv"] + QC
    print(sub.groupby("sex")[cols].agg(["mean", "median", "min", "max"]).round(3).T.unstack().to_string())
    f, m = (sub.loc[sub["sex"] == s, cols] for s in ("Female", "Male"))
    print("Cohen's d, women - men:", ((f.mean() - m.mean()) / ((f.var() + m.var()) / 2) ** .5).round(2).to_dict())

# %% Save

for measure, tab in data.items():
    name = f"nki-{measure}"
    out = wd / "example" / name
    out.mkdir(parents=True, exist_ok=True)
    save_csv_gz(tab.loc[info.index].round(5), out / f"example-{name}_parc-{PARC}.csv.gz")
    info.round(4).to_csv(out / f"example-{name}_info.csv")
