"""
Reading stored datasets (data/<dataset_id>/), with caching.

Every cache is keyed on the dataset's version (the modification time of its info.json),
so a re-import shows up on the next request without restarting the server.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from fastapi import HTTPException

from importer import DATA_DIR


def path(dataset_id: str, name: str) -> Path:
    if not dataset_id or dataset_id.startswith(".") or "/" in dataset_id:
        raise HTTPException(404, f"Dataset '{dataset_id}' not found.")
    p = DATA_DIR / dataset_id / name
    if not p.exists():
        if (DATA_DIR / dataset_id / "info.json").exists():
            if name == "abundance.npz" and (DATA_DIR / dataset_id / "abundance.jsonl").exists():
                raise HTTPException(409, f"Dataset '{dataset_id}' uses the old abundance format. "
                                         "Convert it on the server (no re-download): make import")
            raise HTTPException(409, f"Dataset '{dataset_id}' was imported before this analysis was added. "
                                     "Re-import it on the server: python import_datasets.py --force " + dataset_id)
        raise HTTPException(404, f"Dataset '{dataset_id}' not found.")
    return p


def version(dataset_id: str) -> int:
    """Changes whenever the dataset is re-imported or edited (info.json is written last)."""
    return path(dataset_id, "info.json").stat().st_mtime_ns


def versioned(maxsize: int):
    """lru_cache whose key includes the dataset's version (first argument is dataset_id)."""
    def wrap(fn):
        cached = lru_cache(maxsize=maxsize)(lambda ver, *args: fn(*args))
        def call(dataset_id, *args):
            return cached(version(dataset_id), dataset_id, *args)
        call.__doc__, call.__name__ = fn.__doc__, fn.__name__
        return call
    return wrap


def info(dataset_id: str) -> dict:
    return json.loads(path(dataset_id, "info.json").read_text())


def all_infos() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(DATA_DIR.glob("*/info.json"))
            if not p.parent.name.startswith(".")]


@versioned(8)
def chem_abundance(dataset_id: str) -> np.ndarray:
    """features-with-formula x samples peak areas (rows in chemistry.json order)."""
    return np.load(path(dataset_id, "chemistry_abundance.npy"))


@versioned(4)
def distance(dataset_id: str) -> np.ndarray:
    return np.load(path(dataset_id, "distance_braycurtis.npy"))


@versioned(8)
def pcoa_base(dataset_id: str) -> dict:
    return json.loads(path(dataset_id, "pcoa.json").read_text())


@versioned(32)
def load(dataset_id: str, table: str) -> pd.DataFrame:
    """A stored table (features / annotations / metadata / chemistry...), read once."""
    return pd.read_json(path(dataset_id, f"{table}.json"), orient="records", convert_dates=False)


# ---------------------------------------------------------------------------
# Abundance: features x samples sparse matrix, kept in memory
# ---------------------------------------------------------------------------

class Abundance:
    def __init__(self, matrix: sp.csr_matrix, samples: list[str], feature_ids: np.ndarray):
        self.matrix = matrix                      # features x samples, float32
        self.samples = samples                    # column order
        self.feature_ids = feature_ids            # row order
        self.row = {int(f): i for i, f in enumerate(feature_ids)}
        self.sample_pos = {s: i for i, s in enumerate(samples)}

    def rows(self, feature_ids) -> np.ndarray:
        return np.array([self.row[int(f)] for f in feature_ids if int(f) in self.row], dtype=np.int64)


@versioned(4)
def abundance(dataset_id: str) -> Abundance:
    m = sp.load_npz(path(dataset_id, "abundance.npz")).tocsr()
    idx = json.loads(path(dataset_id, "abundance_index.json").read_text())
    return Abundance(m, idx["samples"], np.asarray(idx["feature_ids"], dtype=np.int64))


def read_abundance(dataset_id: str, feature_ids: list[int]) -> dict[int, list[float]]:
    """Peak area in every sample (sample-list order) per feature."""
    ab = abundance(dataset_id)
    found = [int(f) for f in feature_ids if int(f) in ab.row]
    if not found:
        return {}
    dense = ab.matrix[[ab.row[f] for f in found]].toarray().astype(float)
    return {f: dense[i].tolist() for i, f in enumerate(found)}


# ---------------------------------------------------------------------------
# Metadata columns, aligned to the abundance sample order
# ---------------------------------------------------------------------------

def text(v) -> Optional[str]:
    """A metadata value as text: NaN/blank -> None, 5.0 -> '5'."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    s = str(v).strip()
    return s or None


def metadata_columns(dataset_id: str) -> list[str]:
    return [c for c in load(dataset_id, "metadata").columns if c != "sample"]


def _check_column(dataset_id: str, column: str) -> None:
    md = load(dataset_id, "metadata")
    if column not in md.columns or column == "sample":
        raise HTTPException(422, f"Unknown metadata column '{column}'. Columns: {', '.join(map(str, metadata_columns(dataset_id)))}")


@versioned(256)
def column_text(dataset_id: str, column: str) -> np.ndarray:
    """One metadata column as text (None if missing), for every sample in abundance order."""
    _check_column(dataset_id, column)
    md = load(dataset_id, "metadata").drop_duplicates("sample").set_index("sample")
    s = md[column].reindex(abundance(dataset_id).samples)
    return np.array([text(v) for v in s.tolist()], dtype=object)


@versioned(256)
def column_number(dataset_id: str, column: str) -> np.ndarray:
    """One metadata column as numbers (NaN if missing or not a number), in abundance order."""
    return pd.to_numeric(pd.Series(column_text(dataset_id, column)), errors="coerce").to_numpy(dtype=float)


def sample_values(dataset_id: str, column: str, samples: list[str]) -> pd.Series:
    """One metadata column for the given samples (in that order), as text; missing -> None."""
    ab = abundance(dataset_id)
    vals = column_text(dataset_id, column)
    return pd.Series([vals[ab.sample_pos[s]] if s in ab.sample_pos else None for s in samples], index=samples, dtype=object)


def is_numeric(values) -> bool:
    """Mostly numbers and more than 12 distinct values (else treated as categories)."""
    v = pd.Series(values).dropna()
    nums = pd.to_numeric(v, errors="coerce")
    return bool(len(v) > 0 and nums.notna().mean() >= 0.9 and v.nunique() > 12)


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))  # NaN -> null


@versioned(8)
def features_by_row(dataset_id: str) -> pd.DataFrame:
    """The features table in abundance row order (row i = matrix row i)."""
    f = load(dataset_id, "features").drop_duplicates("feature_id").set_index("feature_id")
    return f.reindex(abundance(dataset_id).feature_ids).reset_index()


@versioned(8)
def chemistry_by_row(dataset_id: str) -> pd.DataFrame:
    """Chemistry columns (formula, NOSC, classes...) in abundance row order; NaN where none."""
    c = load(dataset_id, "chemistry").drop_duplicates("feature_id").set_index("feature_id")
    return c.reindex(abundance(dataset_id).feature_ids)
