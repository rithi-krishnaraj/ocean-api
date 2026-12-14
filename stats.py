"""
The statistics dashboard's four analyses, as the Ocean Metabolome Portal's statistics panel
(ocean-metabolome-portal: MapPage.jsx and backend/main.py) offered them:

    boxplot      one feature's intensity per sample, grouped by a metadata column, with a
                 Mann-Whitney U (2 groups) or Kruskal-Wallis (3+) test
    pcoa         PCoA of a sample x sample distance matrix, with PERMANOVA
    vankrevelen  O/C vs H/C of the 1,000 most intense features with a molecular formula
    nosc         nominal oxidation state of carbon of the same features

Each returns a Result: scalar results (`summary`), tables (DataFrames), the distinct values
of the grouping columns, and warnings. app.py turns it into JSON, and report.py turns it into
the dashboard's figures, tables, summary and caveats.

Feature intensities come from app.py's feature index (a sparse features x samples matrix:
missing and zero both mean "not detected", stored as 0).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from fastapi import HTTPException
from scipy import linalg, sparse, stats
from scipy.spatial import distance as sdist

import progress

try:
    import numba
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

try:  # optional: SMILES -> formula (the old portal's third formula source)
    from rdkit import Chem as _Chem, RDLogger as _RDLogger
    from rdkit.Chem import rdMolDescriptors as _rdMD
    _RDLogger.DisableLog("rdApp.*")
    HAVE_RDKIT = True
except ImportError:
    HAVE_RDKIT = False


@dataclass
class DatasetView:
    """What the analyses need of one dataset (built by app.py)."""
    name: str
    md: pd.DataFrame                 # metadata as text ("" = missing), index = sample filename, in `samples` order
    samples: list[str]               # the feature table's samples that the metadata lists
    intensities: sparse.csr_matrix   # features x samples, 0 = not detected
    features: pd.DataFrame           # metabolite, row_id, mz, rt, annotation (rows of `intensities`)
    position: dict                   # metabolite -> row
    annotations: Path                # annotations.parquet (may not exist)


@dataclass
class Result:
    test: str
    dataset: str
    params: dict
    summary: dict
    tables: dict[str, pd.DataFrame]
    groups: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def bad(msg: str) -> HTTPException:
    return HTTPException(422, msg)


def grouping_columns(md: pd.DataFrame) -> list[str]:
    """Metadata columns to filter or group by: every column but the sample name, sorted
    (the old portal's metadata_cols order)."""
    return sorted(c for c in md.columns if c != "filename")


def _natural(values) -> list[str]:
    def key(v):
        try:
            return (0, float(v), "")
        except ValueError:
            return (1, 0.0, v.lower())
    return sorted(set(values), key=key)


def _pick_samples(view: DatasetView, column: str, categories, samples) -> pd.Index:
    """Samples with a value in `column`, of the chosen `categories` and `samples` (None = all),
    as the old portal's PCoA filter."""
    if column not in view.md.columns or column == "filename":
        raise bad(f"'{column}' is not a metadata column of {view.name}.")
    values = view.md[column]
    keep = values != ""
    if categories is not None:
        keep &= values.isin(categories)
    if samples is not None:
        keep &= view.md.index.isin(samples)
    return view.md.index[keep.to_numpy()]


# ---------------------------------------------------------------------------
# Box plot with a group comparison
# ---------------------------------------------------------------------------

def box_stats(values: np.ndarray) -> dict:
    """n, detected, mean, quartiles (NumPy linear interpolation), Tukey whisker ends, min, max."""
    v = np.asarray(values, dtype=np.float64)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    inside = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
    return {"n": int(v.size), "n_detected": int((v > 0).sum()), "mean": float(v.mean()),
            "median": float(med), "q1": float(q1), "q3": float(q3),
            "lowerfence": float(inside.min()), "upperfence": float(inside.max()),
            "min": float(v.min()), "max": float(v.max())}


def compare_groups(groups: dict[str, np.ndarray]) -> dict:
    """Mann-Whitney U (two-sided) for 2 groups, Kruskal-Wallis H for 3+, over the groups
    with at least 2 values. As ocean-api's compare_groups."""
    usable = {k: np.asarray(v, float) for k, v in groups.items() if len(v) >= 2}
    if len(usable) < 2:
        return {"test": None, "statistic": None, "p_value": None, "n_groups": len(usable),
                "note": "Needs at least two groups with 2 or more samples."}
    vals = list(usable.values())
    name = "Mann-Whitney U" if len(vals) == 2 else "Kruskal-Wallis"
    if np.ptp(np.concatenate(vals)) == 0:
        return {"test": name, "statistic": 0.0, "p_value": 1.0, "n_groups": len(vals),
                "note": "All values are identical."}
    if len(vals) == 2:
        r = stats.mannwhitneyu(vals[0], vals[1], alternative="two-sided")
        # rank-biserial correlation, from -1 to 1: positive when the first group tends to be higher
        effect_name, effect = "rank-biserial r", 2 * float(r.statistic) / (len(vals[0]) * len(vals[1])) - 1
    else:
        r = stats.kruskal(*vals)
        # epsilon squared (Tomczak & Tomczak 2014), from 0 to 1: H / (N - 1)
        effect_name, effect = "epsilon squared", float(r.statistic) / (sum(len(v) for v in vals) - 1)
    return {"test": name, "statistic": float(r.statistic), "p_value": float(r.pvalue),
            "effect_size_name": effect_name, "effect_size": effect,
            "n_groups": len(vals), "note": None,
            "groups_tested": list(usable)}


def boxplot(view: DatasetView, metabolite: str, group_by: str, groups=None, samples=None) -> Result:
    pos = view.position.get(metabolite)
    if pos is None:
        raise bad(f"No feature '{metabolite}' in {view.name}.")
    if group_by not in view.md.columns or group_by == "filename":
        raise bad(f"'{group_by}' is not a metadata column of {view.name}.")
    raw = view.md[group_by]
    label = raw.where(raw != "", "N/A")   # as the old box plot
    keep = np.ones(len(view.samples), dtype=bool)
    if groups is not None:            # metadata values; "" = samples with no value
        keep &= raw.isin(groups).to_numpy()
    if samples is not None:
        keep &= view.md.index.isin(samples)
    if not keep.any():
        raise bad("No samples left after the group and sample selection.")
    row = view.intensities.getrow(pos).toarray().ravel()
    values = pd.DataFrame({"sample_id": view.md.index[keep], "group": label[keep].to_numpy(),
                           "intensity": row[keep]})

    order = sorted(values["group"].unique())    # the old box plot sorts groups by name
    by_group = {g: values.loc[values["group"] == g, "intensity"].to_numpy() for g in order}
    box = pd.DataFrame([{"group": g, **box_stats(v)} for g, v in by_group.items()])
    test = compare_groups(by_group)
    feat = view.features.iloc[pos]
    warnings = []
    if test["test"] is None:
        warnings.append(test["note"])
    small = [g for g, v in by_group.items() if len(v) < 2]
    if small and test["test"]:
        warnings.append(f"Left out of the test (fewer than 2 samples): {', '.join(small)}.")
    summary = {
        "metabolite": metabolite, "row_id": feat["row_id"], "annotation": feat["annotation"] or None,
        "row_mz": None if pd.isna(feat["mz"]) else float(feat["mz"]),
        "row_retention_time": None if pd.isna(feat["rt"]) else float(feat["rt"]),
        "group_by": group_by, "n_samples": len(values), "n_groups": len(order),
        "n_detected": int((values["intensity"] > 0).sum()),
        "test": test["test"], "statistic": test["statistic"], "p_value": test["p_value"],
        "effect_size_name": test.get("effect_size_name"), "effect_size": test.get("effect_size"),
        "n_groups_tested": test["n_groups"], "groups_tested": test.get("groups_tested"), "note": test["note"],
    }
    return Result("boxplot", view.name, {}, summary, {"values": values, "box_stats": box},
                  {"group": order}, warnings)


# ---------------------------------------------------------------------------
# Distances, PCoA, PERMANOVA
# ---------------------------------------------------------------------------

METRICS = ("braycurtis", "canberra", "chebyshev", "cityblock", "correlation", "cosine", "euclidean",
           "hamming", "jaccard", "matching", "minkowski", "seuclidean", "sqeuclidean")
DENSE_LIMIT_BYTES = 2 << 30   # metrics other than Bray-Curtis need a dense samples x features matrix

# Progress bar steps, and how fast each goes (measured on 8 cores; the bar's time left
# corrects for a faster or slower server as it runs)
PREPARE_STEP = "Preparing the samples' intensities"
DISTANCE_STEP = "Calculating distances between samples"
PCOA_STEP = "Calculating principal coordinates"
PERMANOVA_STEP = "Running PERMANOVA"
BRAY_CURTIS_ENTRIES_PER_SECOND = 8e6     # detected intensities, sorted by sample (one core)
BRAY_CURTIS_PAIRS_PER_SECOND = 1.6e9     # sample pairs within a feature
DENSE_ENTRIES_PER_SECOND = 3e7           # detected intensities, to a dense table
DENSE_VALUES_PER_SECOND = {             # sample pairs x features, one core (SciPy)
    "canberra": 5e7, "chebyshev": 1.2e8, "cityblock": 8e7, "correlation": 2e8, "cosine": 2.4e8,
    "euclidean": 1.3e8, "hamming": 9e7, "jaccard": 1.7e7, "matching": 5e7, "minkowski": 9e7,
    "seuclidean": 1.2e8, "sqeuclidean": 9e7,
}
EIGEN_PER_SECOND = 1.6e10                # samples cubed
PERMANOVA_PAIRS_PER_SECOND = 1.8e9       # sample pairs x permutations


def _min_sums_numpy(indptr, idx, val, n):
    S = np.zeros((n, n))
    for f in range(len(indptr) - 1):
        i, v = idx[indptr[f]:indptr[f + 1]], val[indptr[f]:indptr[f + 1]]
        if len(i):
            S[np.ix_(i, i)] += np.minimum.outer(v, v)
    return S


if HAVE_NUMBA:
    @numba.njit(cache=True)
    def _by_sample(indptr, idx, n):  # pragma: no cover - compiled
        # for each sample: the features it occurs in (sfeat), where in idx (spos), and
        # how many pairs it is in (work: the samples sharing each of its features)
        nf = len(indptr) - 1
        work = np.zeros(n)
        counts = np.zeros(n + 1, np.int64)
        for p in range(len(idx)):
            counts[idx[p] + 1] += 1
        sptr = np.cumsum(counts)
        sfeat = np.empty(len(idx), np.int64)
        spos = np.empty(len(idx), np.int64)
        fill = sptr[:-1].copy()
        for f in range(nf):
            for p in range(indptr[f], indptr[f + 1]):
                s = idx[p]
                sfeat[fill[s]] = f
                spos[fill[s]] = p
                fill[s] += 1
                work[s] += indptr[f + 1] - indptr[f]
        return sptr, sfeat, spos, work

    @numba.njit(parallel=True, cache=True)
    def _min_sums_rows(indptr, idx, val, sptr, sfeat, spos, S, lo, hi):  # pragma: no cover - compiled
        # S[a, b] = sum over features of min(x_a, x_b) for samples a in lo..hi-1, visiting only
        # the samples each feature occurs in (from ocean-api/analysis.py). Parallel over a.
        for a in numba.prange(lo, hi):
            row = S[a]
            for q in range(sptr[a], sptr[a + 1]):
                f = sfeat[q]
                va = val[spos[q]]
                for p in range(indptr[f], indptr[f + 1]):
                    vb = val[p]
                    row[idx[p]] += va if va < vb else vb

    def _min_sums(indptr, idx, val, n):
        """In about 50 parts of equal work, so the progress bar can follow."""
        sptr, sfeat, spos, work = _by_sample(indptr, idx, n)
        progress.update(DISTANCE_STEP)
        cumulative = np.cumsum(work)
        total = cumulative[-1] if n else 0.0
        cuts = np.searchsorted(cumulative, total * np.arange(1, 50) / 50, side="right")
        edges = [0, *sorted({int(c) for c in cuts if 0 < c < n}), n]
        S = np.zeros((n, n))
        for lo, hi in zip(edges, edges[1:]):
            _min_sums_rows(indptr, idx, val, sptr, sfeat, spos, S, lo, hi)
            progress.update(DISTANCE_STEP, cumulative[hi - 1] / total if total else 1.0)
        return S
else:  # pragma: no cover
    _min_sums = _min_sums_numpy


def bray_curtis(X: sparse.csr_matrix) -> np.ndarray:
    """Bray-Curtis between the columns (samples) of a features x samples matrix of peak areas:
    BC(a, b) = sum|x_a - x_b| / sum(x_a + x_b) = 1 - 2 sum min(x_a, x_b) / (T_a + T_b).
    Exact; visits only the non-zero entries. Two all-zero samples get 0."""
    X = sparse.csr_matrix(X, dtype=np.float64)
    X.sort_indices()
    n = X.shape[1]
    S = _min_sums(X.indptr.astype(np.int64), X.indices.astype(np.int64), X.data, n)
    T = np.asarray(X.sum(axis=0)).ravel()
    denom = T[:, None] + T[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        D = np.where(denom > 0, 1.0 - 2.0 * S / denom, 0.0)
    D = np.clip((D + D.T) / 2, 0.0, 1.0)
    np.fill_diagonal(D, 0.0)
    return D


def _pairwise(A: np.ndarray, metric: str) -> np.ndarray:
    """As squareform(pdist(A, metric)), a block of rows at a time (about a second each) so the
    progress bar can follow and the calculation can be stopped."""
    n = A.shape[0]
    extra = {"V": np.var(A, axis=0, ddof=1)} if metric == "seuclidean" else {}
    D = np.zeros((n, n))
    block = max(1, int(DENSE_VALUES_PER_SECOND[metric] / max(n * A.shape[1], 1)))
    total = n * (n + 1) / 2
    done = 0
    progress.update(DISTANCE_STEP)
    for lo in range(0, n, block):
        hi = min(lo + block, n)
        D[lo:hi, lo:] = sdist.cdist(A[lo:hi], A[lo:], metric=metric, **extra)
        done += (hi - lo) * (n - lo) - (hi - lo) * (hi - lo - 1) / 2
        progress.update(DISTANCE_STEP, done / total)
    D = np.triu(D, 1)
    return D + D.T


def distance_matrix(X: sparse.csr_matrix, metric: str) -> np.ndarray:
    """Distances between the samples (columns) of X, a features x samples matrix with missing = 0."""
    progress.update(PREPARE_STEP)
    if metric == "braycurtis":
        return bray_curtis(X)
    X = X[np.flatnonzero(X.getnnz(axis=1))]   # features detected in none of these samples (as the old portal)
    if X.shape[0] * X.shape[1] * 8 > DENSE_LIMIT_BYTES:
        raise bad(f"{X.shape[1]:,} samples x {X.shape[0]:,} features is too large for the {metric} "
                  "distance; use braycurtis or select fewer samples.")
    with np.errstate(invalid="ignore", divide="ignore"):
        D = _pairwise(X.T.toarray(), metric)
    if not np.isfinite(D).all():
        raise bad(f"The {metric} distance is undefined for some of these samples (e.g. a sample with no "
                  "detected features, or a feature with no variance); choose another metric or other samples.")
    return D


def pcoa(D: np.ndarray, dims: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Classical PCoA (ocean-api/analysis.py). Returns (coordinates n x dims, proportion
    explained per axis = eigenvalue / trace of the centred matrix, as scikit-bio)."""
    n = D.shape[0]
    dims = max(1, min(dims, n - 1))
    A = -0.5 * np.asarray(D, dtype=np.float64) ** 2
    A -= A.mean(axis=0, keepdims=True)
    A -= A.mean(axis=1, keepdims=True)
    trace = float(np.trace(A))
    vals, vecs = linalg.eigh(A, subset_by_index=[n - dims, n - 1])
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    coords = vecs * np.sqrt(np.clip(vals, 0, None))
    # sign convention: largest-magnitude loading positive, so axes don't flip between runs
    flip = np.sign(coords[np.abs(coords).argmax(axis=0), np.arange(coords.shape[1])])
    coords *= np.where(flip == 0, 1, flip)
    return coords, (vals / trace if trace else np.zeros_like(vals))


def _within_ss_numpy(D2, labels, sizes):
    G = np.eye(len(sizes))[labels]
    return float((np.einsum("ij,ik,jk->k", D2, G, G) / 2 / sizes).sum())


if HAVE_NUMBA:
    @numba.njit(parallel=True, cache=True)
    def _within_ss_many(D2, label_sets, sizes):  # pragma: no cover - compiled
        out = np.zeros(label_sets.shape[0])
        n = D2.shape[0]
        for p in numba.prange(label_sets.shape[0]):
            labels = label_sets[p]
            acc = np.zeros(len(sizes))
            for i in range(n):
                gi = labels[i]
                row = D2[i]
                for j in range(i + 1, n):
                    if labels[j] == gi:
                        acc[gi] += row[j]
            out[p] = (acc / sizes).sum()
        return out
else:  # pragma: no cover
    def _within_ss_many(D2, label_sets, sizes):
        return np.array([_within_ss_numpy(D2, l, sizes) for l in label_sets])


def permanova(D: np.ndarray, groups, permutations: int = 999, seed: int = 0) -> dict:
    """PERMANOVA (Anderson 2001): pseudo-F, permutation p-value, R² (ocean-api/analysis.py)."""
    codes, names = pd.factorize(pd.Series(list(groups)).astype(str))
    n, k = len(codes), len(names)
    sizes = np.bincount(codes, minlength=k).astype(np.float64)
    D2 = np.ascontiguousarray(np.asarray(D, dtype=np.float64) ** 2)
    ss_total = D2[np.triu_indices(n, 1)].sum() / n
    rng = np.random.default_rng(seed)
    label_sets = np.vstack([codes] + [rng.permutation(codes) for _ in range(permutations)]).astype(np.int64)
    ss_w = np.empty(len(label_sets))
    progress.update(PERMANOVA_STEP)
    for lo in range(0, len(label_sets), 50):   # 50 at a time, so the progress bar can follow
        ss_w[lo:lo + 50] = _within_ss_many(D2, label_sets[lo:lo + 50], sizes)
        progress.update(PERMANOVA_STEP, min(lo + 50, len(label_sets)) / len(label_sets))
    f = ((ss_total - ss_w) / (k - 1)) / (ss_w / (n - k))
    f_stat = float(f[0])
    hits = int((f[1:] >= f_stat).sum())
    return {"pseudo_F": f_stat, "p_value": (hits + 1) / (permutations + 1),
            "R2": float(1 - ss_w[0] / ss_total), "permutations": permutations,
            "n_samples": n, "n_groups": k}


def _pcoa_seconds(view: DatasetView, n: int, distance_metric: str) -> dict:
    """The expected seconds of each step of a PCoA of n of the dataset's samples."""
    per_feature = np.diff(view.intensities.indptr).astype(np.float64)
    share = n / max(view.intensities.shape[1], 1)    # as if the chosen samples were typical
    entries = view.intensities.nnz * share
    if distance_metric == "braycurtis":
        prepare = entries / BRAY_CURTIS_ENTRIES_PER_SECOND
        distance = (per_feature ** 2).sum() * share ** 2 / BRAY_CURTIS_PAIRS_PER_SECOND
    else:
        prepare = entries / DENSE_ENTRIES_PER_SECOND
        features = (per_feature > 0).sum()
        distance = n * n / 2 * features / DENSE_VALUES_PER_SECOND[distance_metric]
    return {PREPARE_STEP: prepare, DISTANCE_STEP: distance, PCOA_STEP: n ** 3 / EIGEN_PER_SECOND,
            PERMANOVA_STEP: 1000 * n * n / 2 / PERMANOVA_PAIRS_PER_SECOND}


def pcoa_permanova(view: DatasetView, distance_metric: str, attribute: str, categories=None, samples=None,
                   color_by: Optional[str] = None, x_axis: str = "PC1", y_axis: str = "PC2",
                   distances=None) -> Result:
    """As the old portal's /api/map/pcoa. `distances(samples, metric)` may supply a cached
    distance matrix."""
    color_by = color_by or attribute
    if color_by not in view.md.columns or color_by == "filename":
        raise bad(f"'{color_by}' is not a metadata column of {view.name}.")
    chosen = sorted(_pick_samples(view, attribute, categories, samples))   # sorted, as the old portal
    if len(chosen) < 2:
        raise bad(f"PCoA needs at least 2 samples; {len(chosen)} left after filtering.")
    cols = [view.md.index.get_loc(s) for s in chosen]
    progress.plan(_pcoa_seconds(view, len(chosen), distance_metric))
    D = distances(tuple(chosen), distance_metric) if distances else \
        distance_matrix(view.intensities[:, cols], distance_metric)
    progress.update(PCOA_STEP)
    coords, explained = pcoa(D)
    k = coords.shape[1]
    axes = [f"PC{i + 1}" for i in range(k)]
    for a in (x_axis, y_axis):
        if a not in axes:
            raise bad(f"{a} is not available: {len(chosen)} samples give axes PC1 to PC{k}.")

    md = view.md.loc[chosen]
    coordinates = pd.DataFrame(coords, columns=axes)
    coordinates.insert(0, "sample_id", chosen)
    for c in dict.fromkeys([color_by, attribute]):
        coordinates[c] = md[c].where(md[c] != "", "N/A").to_numpy()
    variance = pd.DataFrame({"axis": axes, "percent_explained": explained * 100})

    warnings = []
    # PERMANOVA over the analysed samples that have a value for color_by
    has = (md[color_by] != "").to_numpy()
    counts = md.loc[has, color_by].value_counts()
    perm = None
    if len(counts) >= 2 and counts.min() >= 2:
        idx = np.flatnonzero(has)
        perm = permanova(D[np.ix_(idx, idx)], md[color_by].to_numpy()[idx])
    else:
        warnings.append(f"PERMANOVA was not run: it needs at least 2 groups of {color_by} with at least "
                        f"2 samples each (found {len(counts)} group(s), smallest {int(counts.min()) if len(counts) else 0}).")
    if (~has).any():
        warnings.append(f"{int((~has).sum())} samples have no {color_by} value and are left out of PERMANOVA.")
    if (explained < 0).any() or explained.sum() > 1 + 1e-9:
        warnings.append("The distance is not Euclidean: some eigenvalues are negative, so the "
                        "proportions explained are relative to a trace that includes them.")

    rows = [("method name", "PERMANOVA"), ("test statistic name", "pseudo-F")]
    if perm:
        rows += [("sample size", perm["n_samples"]), ("number of groups", perm["n_groups"]),
                 ("test statistic", perm["pseudo_F"]), ("p-value", perm["p_value"]),
                 ("number of permutations", perm["permutations"]), ("R2", perm["R2"])]
    table = pd.DataFrame(rows if perm else [], columns=["metric", "value"])
    xi, yi = axes.index(x_axis), axes.index(y_axis)
    summary = {
        "n_samples": len(chosen), "distance_metric": distance_metric, "attribute": attribute,
        "color_by": color_by, "x_axis": x_axis, "y_axis": y_axis,
        "x_percent_explained": float(explained[xi] * 100), "y_percent_explained": float(explained[yi] * 100),
        "permanova": perm,
    }
    groups = {c: _natural(coordinates[c]) for c in dict.fromkeys([color_by, attribute])}
    return Result("pcoa", view.name, {}, summary,
                  {"coordinates": coordinates, "variance": variance, "permanova": table}, groups, warnings)


# ---------------------------------------------------------------------------
# Molecular formulas: Van Krevelen and NOSC
# ---------------------------------------------------------------------------

CLASS_COLUMNS = ("superclass", "class", "subclass",
                 "npclassifier_superclass", "npclassifier_class", "npclassifier_pathway")
TOP_FEATURES = 1000
FORMULA_STEP = "Finding molecular formulas in the annotations"
MEAN_STEP = "Averaging intensities over the biological samples"
ANNOTATIONS_PER_SECOND = 10_000
INTENSITIES_PER_SECOND = 6e7
BLANK_PATTERN = "blank|control|qc|solvent|media"
_MISSING = {"", "nan", "none", "null", "n/a", "na", "-", "--", "?", "unknown"}


def _row_id(v) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    s = str(v).strip()
    return s[:-2] if s.endswith(".0") else s


def _clean(v) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return ""
    s = str(v).strip()
    return "" if s.lower() in _MISSING else s


def formula_from_inchi(inchi: str) -> str:
    """The formula layer of an InChI. Also reads one in quotes or without the "InChI=" prefix."""
    s = _clean(inchi).strip('"\' ')
    if s.startswith("1S/"):
        s = "InChI=" + s
    if s.startswith("InChI=") and "/" in s:
        parts = s.split("/")
        if len(parts) >= 2 and parts[1].strip():
            return parts[1].strip()
    return ""


def formula_from_smiles(smiles: str) -> str:
    s = _clean(smiles)
    if not s or not HAVE_RDKIT:
        return ""
    try:
        mol = _Chem.MolFromSmiles(s)
        return _rdMD.CalcMolFormula(mol) if mol is not None else ""
    except Exception:
        return ""


def element_counts(formula: str) -> dict:
    """Atom counts of a formula such as 'C6H12O6'. For a salt or hydrate written with dots
    ('C37H36N2O9S3.2H3N') only the part with the most carbon is counted."""
    best: dict = {}
    for part in str(formula).split("."):
        counts: dict = {}
        for elem, n in re.findall(r"([A-Z][a-z]?)(\d*)", part):
            counts[elem] = counts.get(elem, 0) + (int(n) if n else 1)
        if counts.get("C", 0) > best.get("C", 0):
            best = counts
    return best


def nosc(counts: dict) -> float:
    """NOSC = 4 - (4C + H - 3N - 2O + 5P - 2S) / C (LaRowe & Van Cappellen 2011, neutral molecule)."""
    c = counts["C"]
    h, n, o, p, s = (counts.get(e, 0) for e in ("H", "N", "O", "P", "S"))
    return 4 - (4 * c + h - 3 * n - 2 * o + 5 * p - 2 * s) / c


def _col(names, *wanted, lower=False):
    for w in wanted:
        for n in names:
            if (n.lower() == w.lower()) if lower else (n == w):
                return n
    return None


def formula_features(view: DatasetView, include_msbuddy: bool) -> dict:
    """The features with a molecular formula, and the TOP_FEATURES most intense of them, as
    the old portal's _top_formula_rows: formula from the annotation's InChI, else the table's
    formula column, else its SMILES (RDKit); MSBuddy predictions only if asked; mean
    intensity over the biological samples (not blanks/controls/QC). One point per feature
    (its first annotation with a formula)."""
    total = len(view.features)
    empty = {"rows": pd.DataFrame(), "total_features": total, "annotated_features": 0, "sources": {}}
    if not view.annotations.exists():
        return {**empty, "message": "This dataset has no annotation table."}
    names = pq.ParquetFile(view.annotations).schema_arrow.names
    id_col = _col(names, "#Scan#", "row ID", "row_id", "query_scan")
    if not id_col:
        return {**empty, "message": "The annotation table has no feature ID column."}
    cols = {
        "formula": _col(names, "molecular_formula", "formula", lower=True),
        "inchi": _col(names, "inchi", lower=True),
        "smiles": _col(names, "smiles", "smile", lower=True),
        "name": _col(names, "Compound_Name", "compound_name", "NAME", "name"),
        "spectrum": _col(names, "SpectrumID", "SPECTRUMID"),
        **{c: _col(names, c) for c in CLASS_COLUMNS},
    }
    read = [id_col, *dict.fromkeys(c for c in cols.values() if c)]
    an = pq.read_table(view.annotations, columns=read).to_pandas()

    feature_pos = {}
    for i, rid in enumerate(view.features["row_id"]):
        feature_pos.setdefault(rid, i)
    picked, sources = {}, {"formula column": 0, "inchi": 0, "smiles": 0, "msbuddy": 0}
    records = an.to_dict("records")
    progress.plan({FORMULA_STEP: len(records) / ANNOTATIONS_PER_SECOND,
                   MEAN_STEP: view.intensities.nnz / INTENSITIES_PER_SECOND})
    for n, rec in enumerate(records):
        if n % 2000 == 0:
            progress.update(FORMULA_STEP, n / len(records))
        rid = _row_id(rec[id_col])
        if rid not in feature_pos or rid in picked:
            continue
        name = _clean(rec.get(cols["name"])) if cols["name"] else ""
        msb = (cols["spectrum"] and str(rec.get(cols["spectrum"]) or "").startswith("MSB_")) or name.startswith("MSBuddy:")
        if msb and not include_msbuddy:
            continue
        # the InChI first: it is the structure's own formula (library formula columns have mistakes)
        formula, source = "", ""
        if cols["inchi"] and formula_from_inchi(rec.get(cols["inchi"])):
            formula, source = formula_from_inchi(rec[cols["inchi"]]), "inchi"
        elif cols["formula"] and _clean(rec.get(cols["formula"])):
            formula, source = _clean(rec[cols["formula"]]), "formula column"
        elif cols["smiles"] and formula_from_smiles(rec.get(cols["smiles"])):
            formula, source = formula_from_smiles(rec[cols["smiles"]]), "smiles"
        if not formula:
            continue
        counts = element_counts(formula)
        if not counts.get("C"):
            continue
        source = "msbuddy" if msb else source
        sources[source] += 1
        picked[rid] = {"formula": formula, "formula_source": source, "compound_name": name, "counts": counts,
                       **{c: (_clean(rec.get(cols[c])) if cols[c] else "") or "Unclassified" for c in CLASS_COLUMNS}}

    # mean intensity over the biological samples
    progress.update(MEAN_STEP)
    md = view.md
    blank = np.zeros(len(md), dtype=bool)
    for c in md.columns:
        blank |= md[c].str.lower().str.contains(BLANK_PATTERN, regex=True).to_numpy()
    bio = np.flatnonzero(~blank) if (~blank).any() else np.arange(len(md))
    mean = np.asarray(view.intensities[:, bio].sum(axis=1)).ravel() / len(bio)

    positions = np.array([feature_pos[r] for r in picked], dtype=np.int64)
    rows = []
    if len(positions):
        order = positions[np.argsort(-mean[positions], kind="stable")][:TOP_FEATURES]
        for pos in order.tolist():
            f = view.features.iloc[pos]
            p = picked[f["row_id"]]
            counts = p.pop("counts") if "counts" in p else element_counts(p["formula"])
            intensity = float(mean[pos])
            c = counts["C"]
            rows.append({
                "metabolite": f["metabolite"], "row_id": f["row_id"], **{k: p[k] for k in ("formula", "formula_source", "compound_name")},
                "intensity": intensity,
                "o_c": counts.get("O", 0) / c, "h_c": counts.get("H", 0) / c, "nosc": nosc(counts),
                **{k: p[k] for k in CLASS_COLUMNS},
                # marker size, as the old plots: clip(1.5 log10(mean intensity), 5, 18); 6 if 0
                "marker_size": float(np.clip(1.5 * np.log10(intensity), 5, 18)) if intensity > 0 else 6.0,
            })
    return {"rows": pd.DataFrame(rows), "total_features": total, "annotated_features": len(picked),
            "sources": sources, "n_bio_samples": len(bio), "n_blank_samples": int(blank.sum())}


def _filter_points(rows: pd.DataFrame, filter_by: str, categories, search: str) -> pd.DataFrame:
    if rows.empty:
        return rows
    keep = np.ones(len(rows), dtype=bool)
    if categories is not None:
        keep &= rows[filter_by].isin(categories).to_numpy()
    q = (search or "").strip().lower()
    if q:   # the old plots' search fields
        hit = np.zeros(len(rows), dtype=bool)
        for c in ("metabolite", "formula", "compound_name", "superclass", "class", "subclass"):
            hit |= rows[c].str.lower().str.contains(q, regex=False).to_numpy()
        keep &= hit
    return rows[keep].reset_index(drop=True)


def formula_plot(test: str, view: DatasetView, base: dict, include_msbuddy: bool, color_by: str,
                 filter_by: str, categories=None, search: str = "") -> Result:
    """Van Krevelen ("vankrevelen") or carbon oxidation state ("nosc") of the top features."""
    rows = base["rows"]
    points = _filter_points(rows, filter_by, categories, search)
    warnings = []
    if base.get("message"):
        warnings.append(base["message"])
    if rows.empty:
        warnings.append("No feature of this dataset has a molecular formula, so there is nothing to plot.")
    elif points.empty:
        warnings.append("No points match the class selection and search.")
    if not rows.empty and (rows[list(CLASS_COLUMNS)] == "Unclassified").all().all():
        warnings.append("The annotation table has no compound classes (CANOPUS/NPClassifier): every point is 'Unclassified'.")
    keep = ["metabolite", "row_id", "formula", "formula_source", "compound_name", "intensity",
            *(["o_c", "h_c", "marker_size"] if test == "vankrevelen" else ["nosc"]), *CLASS_COLUMNS]
    points = points[keep] if not points.empty else pd.DataFrame(columns=keep)
    counts = points[color_by].value_counts() if not points.empty else pd.Series(dtype=int)
    class_counts = pd.DataFrame({"class": counts.index.astype(str), "n_points": counts.to_numpy()})
    sources = pd.DataFrame({"source": list(base["sources"]), "n_features": list(base["sources"].values())})
    tables = {"points": points, "class_counts": class_counts, "formula_sources": sources}
    summary = {
        "total_features": base["total_features"], "annotated_features": base["annotated_features"],
        "top_features": len(rows), "n_points": len(points), "n_color_groups": len(counts),
        "color_by": color_by, "filter_by": filter_by, "msbuddy_included": include_msbuddy,
        "n_bio_samples": base.get("n_bio_samples"), "n_blank_samples": base.get("n_blank_samples"),
        "rdkit_available": HAVE_RDKIT,
    }
    if test == "nosc":
        summary["median_nosc"] = float(points["nosc"].median()) if len(points) else None
        per = []
        for cls, g in points.groupby(color_by, sort=False):
            q1, med, q3 = np.percentile(g["nosc"], [25, 50, 75])
            per.append({"class": cls, "n_points": len(g), "median_nosc": float(med),
                        "q1_nosc": float(q1), "q3_nosc": float(q3)})
        tables["nosc_by_class"] = pd.DataFrame(per, columns=["class", "n_points", "median_nosc", "q1_nosc", "q3_nosc"]) \
            .sort_values("median_nosc", ascending=False, ignore_index=True)
    groups = {c: sorted(points[c].unique()) for c in dict.fromkeys([color_by, filter_by])} if len(points) else {}
    return Result(test, view.name, {}, summary, tables, groups, warnings)
