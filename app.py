"""
Ocean Portal API: holds the portal's datasets.

Each dataset is a GNPS task (FBMN or Everything Bagel) imported into data/<name>/ by
importer.py, which fetches it from GNPS2 (or GNPS1):
info.json (name, workflow, task ID, source GNPS2/GNPS1) plus its feature, metadata and
annotation tables as Parquet (see tables.py).

    GET    /api/datasets                          every dataset: name, workflow, task ID, tables, import status
    GET    /api/datasets/{name}                   one dataset, with each table's size
    GET    /api/datasets/{name}/tables/{table}    a page of a table (features, metadata, annotations)
    POST   /api/datasets                          add a dataset: {"task_id", "dataset_name"}; imports in the background
                                                  (its metadata must have latitude and longitude columns)
    POST   /api/datasets/upload                   add a dataset from uploaded files (multipart: dataset_name,
                                                  features, metadata, optional annotations; csv, tsv,
                                                  txt, xlsx or parquet); converts in the background
    PATCH  /api/datasets/{name}                   rename it, re-import it from another task ID, hide it
                                                  (`hidden`) and/or hide metadata columns (`hidden_columns`)
    DELETE /api/datasets/{name}                   delete it
    DELETE /api/imports/failed                    clear every failed import's message
    GET    /api/samples                           every sample (metadata row) of the saved datasets
    POST   /api/samples/search                    samples of chosen datasets, filtered by the metadata
                                                  categories they share (optionally with one feature's
                                                  intensities)
    GET    /api/metabolites                       every feature (metabolite) of the saved datasets
    POST   /api/metabolites/search                features detected in the samples a sample search keeps,
                                                  by row ID / m/z / RT / annotation
    GET    /api/samples/metabolites?dataset=&sample=   the features detected in one sample, most intense first
                                                  (optional search=, offset=, limit=)
    GET    /api/samples/metadata?dataset=&sample=      one sample's metadata row

Statistics dashboard (stats.py; four analyses):
    GET    /api/stats/options?dataset=            what the forms offer: samples, metadata columns, classes
    POST   /api/stats/{boxplot,pcoa,vankrevelen,nosc}      run one; the full result (no sign-in).
                                                  ?with_report=true adds the dashboard's figures,
                                                  tables, summary and caveats (report.py)
    POST   /api/stats/{test}/jobs                 the same, as a job (for the dashboard's progress bar)
    GET    /api/stats/jobs/{job}                  a job's step, share done, seconds left; when done, its result
    DELETE /api/stats/jobs/{job}                  stop a job

Adding, editing and deleting datasets needs a sign-in (auth.py): POST /api/auth/login
with the username and password of rithi1203 or daniel, then send `Authorization: Bearer <token>`.
Reading is always open.

Admins can hide a dataset, or some of its metadata columns, from the public (visibility.py,
kept in its info.json). New datasets are shown with every column. Hidden datasets and
columns are left out of every public route; signed-in admins still see hidden datasets in
GET /api/datasets[/{name}], with their settings.

index.html (served at /) calls these, shows the data, and adds, edits and deletes datasets.

Run:   uvicorn app:app --reload --port 8002
Docs:  http://localhost:8002/docs
"""
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import traceback
from bisect import bisect_right
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

import auth
import progress
import report
import stats
import visibility
from importer import (ImportFailed, check_file_type, check_name, check_task_id, delete_dataset,
                      remove_leftovers, rename_dataset, upload_folder)
from tables import DATA_DIR, TABLES, compound_names, json_rows, parquet_path

APP_DIR = Path(__file__).parent
Table = Literal["features", "metadata", "annotations"]

DATA_DIR.mkdir(exist_ok=True)
remove_leftovers()

app = FastAPI(title="Ocean Portal API")
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.include_router(auth.router)


def dataset_dir(name: str) -> Path:
    folder = DATA_DIR / name
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not (folder / "info.json").exists():
        raise HTTPException(404, f"Dataset '{name}' not found.")
    return folder


def public_dataset_dir(name: str) -> Path:
    """A dataset the public may see: 404 for one an admin has hidden."""
    folder = dataset_dir(name)
    if visibility.is_hidden(name):
        raise HTTPException(404, f"Dataset '{name}' not found.")
    return folder


# ---- Reading tables ------------------------------------------------------------

@lru_cache(maxsize=64)
def _parquet_info(path: str, mtime: float) -> tuple[int, list[str], tuple[int, ...]]:
    """A Parquet file's row count, column names and the first row of each row group,
    from its header alone."""
    f = pq.ParquetFile(path)
    starts, row = [], 0
    for i in range(f.num_row_groups):
        starts.append(row)
        row += f.metadata.row_group(i).num_rows
    return f.metadata.num_rows, f.schema_arrow.names, tuple(starts)


@lru_cache(maxsize=32)
def _read_chunk(path: str, mtime: float, columns: tuple[str, ...], groups: tuple[int, ...]) -> pd.DataFrame:
    """Just these columns of these row groups (kept, so paging within them is instant).
    Tables are saved in row groups of tables.ROW_GROUP_ROWS rows, so a page of a large
    table reads a small part of the file."""
    return pq.ParquetFile(path).read_row_groups(list(groups), columns=list(columns)).to_pandas()


def clear_caches():
    _parquet_info.cache_clear()
    _read_chunk.cache_clear()
    _metadata_frame.cache_clear()
    _forget_removed_indexes()  # the others are rebuilt only if their tables changed
    _coordinates.cache_clear()
    _dataset_view.cache_clear()
    _formula_base.cache_clear()
    with _stats_lock:
        _distance_cache.clear()
        _result_cache.clear()


def table_file(name: str, table: str) -> Path:
    path = parquet_path(dataset_dir(name), table)
    if not path.exists():
        raise HTTPException(404, f"Dataset '{name}' has no {table} table.")
    return path


def table_shape(name: str, table: str) -> tuple[int, int]:
    path = table_file(name, table)
    rows, columns, _ = _parquet_info(str(path), path.stat().st_mtime)
    return rows, len(columns)


# ---- Imports (run importer.py in a separate process) --------------------------

# dataset name -> {"task_id", "status": "importing" | "failed", "step" | "error"};
# an import that succeeds is removed (the dataset is then just there)
imports: dict[str, dict] = {}
imports_lock = threading.Lock()


def start_import(name: str, task_id: str | None) -> None:
    """Import a GNPS task, or with no task ID the files uploaded for this dataset, in the
    background; caller holds imports_lock."""
    imports[name] = {"task_id": task_id, "status": "importing", "step": "Starting"}
    threading.Thread(target=_run_import, args=(name, task_id), daemon=True).start()


def _run_import(name: str, task_id: str | None) -> None:
    args = [task_id, name] if task_id else ["--upload", name]
    proc = subprocess.Popen([sys.executable, "-u", str(APP_DIR / "importer.py"), *args],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=APP_DIR)
    last = ""
    for line in proc.stdout:
        if line.strip():
            last = line.strip()
            with imports_lock:
                imports[name]["step"] = last
    code = proc.wait()
    with imports_lock:
        if code == 0:
            imports.pop(name, None)
        else:
            imports[name] = {"task_id": task_id, "status": "failed",
                          "error": last or f"The import stopped (exit code {code})."}
    clear_caches()
    warm_feature_indexes()


def _status(job: dict | None) -> dict:
    if job is None:
        return {"status": "ready"}
    return {"status": job["status"], "step": job.get("step"), "error": job.get("error")}


# ---- Routes --------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def index():
    """The portal page: index.html, which calls the API and shows the data."""
    return FileResponse(APP_DIR / "index.html")


@app.get("/api/datasets")
def list_datasets(admin: bool = Depends(auth.viewer_is_admin)):
    """Each dataset's name, workflow (FBMN or EB), GNPS task ID and `source` (GNPS2, or
    GNPS1 for an older FBMN task), the tables it has, and its
    import status: `ready`, `importing` (with the current `step`) or `failed` (with the
    `error`). `available` is false for a dataset still being imported for the first time,
    or whose first import failed. `hidden` datasets are listed only for a signed-in admin."""
    with imports_lock:
        pending = {name: dict(job) for name, job in imports.items()}
    datasets = []
    for info in DATA_DIR.glob("*/info.json"):
        folder = info.parent
        if folder.name.startswith("."):
            continue
        try:
            d = json.loads(info.read_text())
        except (OSError, json.JSONDecodeError):
            continue  # being replaced right now
        hidden = bool(d.get("hidden", False))
        job = pending.pop(folder.name, None)
        if hidden and not admin:
            continue
        datasets.append({"dataset_name": folder.name, "workflow": d.get("workflow"),
                         "task_id": d.get("task_id"), "source": d.get("source", "GNPS2"),
                         "tables": [t for t in TABLES if parquet_path(folder, t).exists()],
                         "available": True, "hidden": hidden, **_status(job)})
    for name, job in pending.items():
        datasets.append({"dataset_name": name, "workflow": None, "task_id": job["task_id"], "source": None,
                         "tables": [], "available": False, "hidden": False, **_status(job)})
    datasets.sort(key=lambda d: d["dataset_name"].lower())
    return {"datasets": datasets}


@app.get("/api/datasets/{name}")
def get_dataset(name: str, admin: bool = Depends(auth.viewer_is_admin)):
    """One dataset: name, workflow, task ID, its metadata's latitude and longitude
    columns (`lat_col`, `lon_col`), and the size of each of its tables. For a signed-in
    admin also what is hidden (`hidden`, `hidden_columns`) and every metadata column
    (`metadata_columns`); for the public, a hidden dataset is not found."""
    folder = dataset_dir(name) if admin else public_dataset_dir(name)
    info = json.loads((folder / "info.json").read_text())
    tables = {}
    for table in TABLES:
        try:
            rows, columns = table_shape(name, table)
            tables[table] = {"rows": rows, "columns": columns}
        except HTTPException:
            tables[table] = None
    out = {"dataset_name": name, "workflow": info.get("workflow"), "task_id": info.get("task_id"),
           "source": info.get("source", "GNPS2"),
           "lat_col": info.get("lat_col"), "lon_col": info.get("lon_col"), "tables": tables}
    if admin:
        metadata = parquet_path(folder, "metadata")
        out["hidden"] = bool(info.get("hidden", False))
        out["hidden_columns"] = visibility.hidden_columns(name)
        out["metadata_columns"] = (_parquet_info(str(metadata), metadata.stat().st_mtime)[1]
                                   if metadata.exists() else [])
    return out


@app.get("/api/datasets/{name}/tables/{table}")
def get_table(
    name: str,
    table: Table,
    offset: int = Query(0, ge=0, description="First row"),
    limit: int = Query(50, ge=1, le=1000, description="Number of rows"),
    col_offset: int = Query(0, ge=0, description="First column (the feature table has one column per sample)"),
    col_limit: int = Query(50, ge=1, le=5000, description="Number of columns"),
    admin: bool = Depends(auth.viewer_is_admin),
):
    """A page of one table: features (feature quantification), metadata or annotations.
    `rows` are lists in `columns` order; missing values are null. The public doesn't see
    hidden datasets or hidden metadata columns."""
    if not admin:
        public_dataset_dir(name)
    path = table_file(name, table)
    mtime = path.stat().st_mtime
    total_rows, columns, starts = _parquet_info(str(path), mtime)
    if table == "metadata" and not admin:
        hidden = set(visibility.hidden_columns(name))
        columns = [c for c in columns if c not in hidden]
    wanted = tuple(columns[col_offset: col_offset + col_limit])
    end = min(offset + limit, total_rows)
    if wanted and offset < end:
        # the row groups holding rows offset .. end-1
        first, last = bisect_right(starts, offset) - 1, bisect_right(starts, end - 1) - 1
        chunk = _read_chunk(str(path), mtime, wanted, tuple(range(first, last + 1)))
        page = chunk.iloc[offset - starts[first]: end - starts[first]]
    else:
        page = pd.DataFrame(index=range(max(end - offset, 0)), columns=list(wanted))
    return {
        "dataset_name": name, "table": table,
        "total_rows": total_rows, "total_columns": len(columns),
        "offset": offset, "col_offset": col_offset,
        "columns": [str(c) for c in page.columns],
        "rows": json.loads(page.to_json(orient="values")),  # NaN -> null
    }


# ---- Samples: every dataset's metadata rows, filtered --------------------------

VALUE_LIST_MAX = 100  # a category with at most this many distinct values is filtered by picking values
OPTIONS_VALUES_MAX = 200  # the dashboard's forms list the values of columns with at most this many
NUMERIC_SHARE = 0.9   # a category is numeric when at least this share of its filled values are numbers
# Columns the API adds to the metadata frame; the leading _ keeps them apart from metadata columns.
DATASET_COL = "_dataset"


def _text(v) -> str:
    """A metadata cell as text ("" if missing; 2018.0 -> "2018")."""
    if v is None or (isinstance(v, float) and v != v):
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


@lru_cache(maxsize=32)
def _metadata_frame(path: str, mtime: float) -> pd.DataFrame:
    df = pq.read_table(path).to_pandas()
    df.columns = [str(c) for c in df.columns]
    return df.apply(lambda s: s.map(_text)).astype(object)


def _sample_datasets() -> dict[str, pd.DataFrame]:
    """Every dataset with a metadata table the public may see: name -> its metadata as text,
    without the columns an admin has hidden."""
    frames = {}
    for info in sorted(DATA_DIR.glob("*/info.json"), key=lambda p: p.parent.name.lower()):
        name = info.parent.name
        path = parquet_path(info.parent, "metadata")
        if name.startswith(".") or not path.exists() or visibility.is_hidden(name):
            continue
        try:
            md = _metadata_frame(str(path), path.stat().st_mtime)
        except (OSError, ValueError):
            continue  # being replaced right now
        hidden = [c for c in visibility.hidden_columns(name) if c in md.columns]
        frames[name] = md.drop(columns=hidden) if hidden else md
    return frames


class SampleFilter(BaseModel):
    values: list[str] | None = None   # keep samples with one of these values ("" = empty)
    min: float | None = None          # numeric categories
    max: float | None = None
    contains: str | None = None       # text categories, case-insensitive


class MetaboliteRef(BaseModel):
    dataset: str
    metabolite: str                     # the feature table's `metabolite` value


class SampleQuery(BaseModel):
    datasets: list[str] | None = None  # omitted or empty: every dataset
    search: str = ""                    # in the sample (file) name
    filters: dict[str, SampleFilter] = {}
    metabolite: MetaboliteRef | None = None  # add each sample's intensity of this feature (from /api/metabolites[/search])
    detected_only: bool = False         # with `metabolite`: only samples where it was detected
    points: bool = False                # also return every matching sample's coordinates
    point_columns: list[str] = []       # with `points`: also each point's value in these metadata columns
    sort: str | None = None             # "dataset", "intensity" or a column name
    desc: bool = False
    offset: int = Field(0, ge=0)
    limit: int = Field(50, ge=1, le=1000)


# ---- Feature intensities (metabolite filtering) --------------------------------
# Per dataset, one row per feature (row ID, m/z, RT, annotation) and a sparse
# features x samples intensity matrix (only detections are stored: feature tables are
# mostly zeros), over the samples the metadata lists.

INTENSITY_COL = "_intensity"
_PEAK_SUFFIX = re.compile(r"\s+peak\s+(area|height)$", re.I)
_MS_EXTENSION = re.compile(r"\.(mzml|mzxml|mzdata|mgf|raw|d|cdf|wiff)$", re.I)


def _sample_key(name: str) -> str:
    """A sample's file name as both tables can be matched on: "A_1.mzML Peak area" and
    "A_1.mzML" both give "a_1"."""
    return _MS_EXTENSION.sub("", _PEAK_SUFFIX.sub("", str(name).strip())).lower()


def _mtimes(name: str) -> tuple:
    folder = DATA_DIR / name
    return tuple(p.stat().st_mtime if p.exists() else 0.0
                 for p in (parquet_path(folder, t) for t in TABLES))


_index_lock = threading.Lock()  # builds one at a time (a large one takes seconds and ~GB)
_indexes: dict[str, tuple[tuple, dict | None]] = {}  # dataset name -> (its tables' mtimes, its index)


def feature_index(name: str) -> dict | None:
    """The dataset's index, built once for each version of its tables. An index that is
    already built is returned at once, without waiting for another dataset's build."""
    mtimes = _mtimes(name)
    built = _indexes.get(name)
    if built and built[0] == mtimes:
        return built[1]
    with _index_lock:
        built = _indexes.get(name)
        if built and built[0] == mtimes:  # built while this request waited
            return built[1]
        _indexes.pop(name, None)  # free the old version's memory before building the new one
        index = _build_feature_index(name)
        _indexes[name] = (mtimes, index)
        return index


def _forget_removed_indexes() -> None:
    """Drop the indexes of datasets that were deleted or renamed."""
    for name in list(_indexes):
        if not (DATA_DIR / name / "info.json").exists():
            _indexes.pop(name, None)


def warm_feature_indexes() -> None:
    """Build every dataset's index ahead of the first metabolite search."""
    for info in DATA_DIR.glob("*/info.json"):
        if not info.parent.name.startswith("."):
            try:
                feature_index(info.parent.name)
            except Exception as e:  # e.g. replaced meanwhile; a request will retry
                print(f"Could not index {info.parent.name}: {e}", file=sys.stderr)


def _build_feature_index(name: str) -> dict | None:
    """None if the dataset has no feature table or none of its columns are the metadata's samples."""
    folder = DATA_DIR / name
    fpath, mpath = parquet_path(folder, "features"), parquet_path(folder, "metadata")
    if not fpath.exists() or not mpath.exists():
        return None
    md = _metadata_frame(str(mpath), mpath.stat().st_mtime)
    if "filename" not in md.columns:
        return None
    feature_file = pq.ParquetFile(fpath)
    columns = feature_file.schema_arrow.names
    column_by_sample = {}
    for c in columns:
        column_by_sample.setdefault(_sample_key(c), c)
    samples, sample_cols, used = [], [], set()
    for filename in md["filename"]:
        c = column_by_sample.get(_sample_key(filename)) if filename else None
        if c and c not in used and c not in ("row ID", "row m/z", "row retention time", "metabolite"):
            used.add(c)
            samples.append(filename)
            sample_cols.append(c)
    if not sample_cols:
        return None

    key_cols = [c for c in ("metabolite", "row ID", "row m/z", "row retention time") if c in columns]
    keys, blocks = [], []
    for i in range(feature_file.num_row_groups):   # a row group at a time: the dense table never is in memory whole
        group = feature_file.read_row_group(i, columns=key_cols + sample_cols)
        keys.append(group.select(key_cols).to_pandas())
        values = group.select(sample_cols).to_pandas().apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        blocks.append(sparse.csr_matrix(np.where(values > 0, values, 0.0)))  # NaN, 0: not detected
        del group, values
    intensities = sparse.vstack(blocks).tocsr()
    key_table = pd.concat(keys, ignore_index=True)

    def text(col):
        return key_table[col].map(_text) if col in key_table.columns else pd.Series([""] * len(key_table))

    row_id = text("row ID")
    metabolite = text("metabolite").where(text("metabolite") != "", row_id)
    names = compound_names(parquet_path(folder, "annotations"))
    annotation = row_id.map(names).fillna("")
    features = pd.DataFrame({
        "metabolite": metabolite, "row_id": row_id,
        "mz": pd.to_numeric(key_table.get("row m/z"), errors="coerce") if "row m/z" in key_table else np.nan,
        "rt": (pd.to_numeric(key_table.get("row retention time"), errors="coerce")
               if "row retention time" in key_table else np.nan),
        "annotation": annotation,
    })
    # for the metabolite search: row IDs and annotations match as lower-cased substrings
    search = {"row_id": row_id.str.strip().str.lower(), "annotation": annotation.str.lower()}
    detected = intensities.copy()
    detected.data = np.ones_like(detected.data, dtype=np.int32)
    order = sorted(range(len(features)), key=lambda i: _natural_key(row_id.iat[i]))
    return {"features": features, "search": search, "intensities": intensities, "detected": detected,
            "order": np.array(order, dtype=np.int64),
            "detected_count": np.asarray(detected.sum(axis=1)).ravel(),
            "samples": samples, "sample_pos": {s: i for i, s in enumerate(samples)},
            "position": {m: i for i, m in enumerate(metabolite)}}


def _allowed(index: dict, filenames) -> np.ndarray:
    allowed = np.zeros(len(index["samples"]), dtype=bool)
    pos = [index["sample_pos"][f] for f in filenames if f in index["sample_pos"]]
    allowed[pos] = True
    return allowed


@lru_cache(maxsize=32)
def _coordinates(name: str, mtime: float) -> dict[str, tuple[float, float]]:
    """filename -> (lat, lon), from the columns the import found (info.json)."""
    folder = DATA_DIR / name
    info = json.loads((folder / "info.json").read_text())
    path = parquet_path(folder, "metadata")
    md = _metadata_frame(str(path), path.stat().st_mtime)
    lat_col, lon_col = info.get("lat_col"), info.get("lon_col")
    if "filename" not in md.columns or lat_col not in md.columns or lon_col not in md.columns:
        return {}
    lat, lon = pd.to_numeric(md[lat_col], errors="coerce"), pd.to_numeric(md[lon_col], errors="coerce")
    ok = lat.between(-90, 90) & lon.between(-180, 180)
    return {f: (round(a, 5), round(b, 5)) for f, a, b in zip(md["filename"][ok], lat[ok], lon[ok])}


def _natural_key(value: str):
    try:
        return (0, float(value), "")
    except ValueError:
        return (1 if value else 2, 0.0, value.lower())


def _filter_samples(q: SampleQuery) -> dict:
    available = _sample_datasets()
    unknown = [n for n in q.datasets or [] if n not in available]
    if unknown:
        raise HTTPException(404, f"No dataset with metadata named {', '.join(map(repr, unknown))}.")
    wanted = set(q.datasets or available)
    names = [n for n in available if n in wanted]
    if not names:
        raise HTTPException(404, "There are no datasets with metadata yet.")

    # the categories: the metadata columns every selected dataset has
    first = available[names[0]]
    common = [c for c in first.columns if all(c in available[n].columns for n in names[1:])]
    df = pd.concat([available[n][common].assign(**{DATASET_COL: n}) for n in names], ignore_index=True)
    sample_col = "filename" if "filename" in common else None

    categories, numeric = {}, {}
    for c in common:
        if c == sample_col:  # pick individual samples, however many there are
            categories[c] = {"column": c, "kind": "values"}
            continue
        filled = df[c][df[c] != ""]
        distinct = filled.nunique()
        if distinct <= VALUE_LIST_MAX:
            categories[c] = {"column": c, "kind": "values"}
            continue
        num = pd.to_numeric(df[c], errors="coerce")
        if len(filled) and num.notna().sum() >= NUMERIC_SHARE * len(filled):
            numeric[c] = num
            categories[c] = {"column": c, "kind": "range", "min": float(num.min()), "max": float(num.max())}
        else:
            categories[c] = {"column": c, "kind": "text", "distinct": int(distinct)}

    masks = {}   # metadata column -> the samples its filter keeps
    for col, f in q.filters.items():
        if col not in categories:
            continue  # not shared by the selected datasets
        m = pd.Series(True, index=df.index)
        if f.values is not None:
            m &= df[col].isin(f.values)
        if col in numeric and f.min is not None:
            m &= numeric[col] >= f.min
        if col in numeric and f.max is not None:
            m &= numeric[col] <= f.max
        if f.contains:
            m &= df[col].str.contains(f.contains, case=False, regex=False)
        masks[col] = m
    search_mask = None
    if q.search.strip() and sample_col:
        search_mask = df[sample_col].str.contains(q.search.strip(), case=False, regex=False)

    def all_but(skip):
        m = pd.Series(True, index=df.index)
        for col, mask in masks.items():
            if col != skip:
                m &= mask
        if search_mask is not None:
            m &= search_mask
        return m

    # for each value, how many samples it would leave given the other filters
    for c, cat in categories.items():
        if cat["kind"] == "values":
            counts = df.loc[all_but(c), c].value_counts()
            cat["values"] = [{"value": v, "count": int(counts.get(v, 0))}
                             for v in sorted(df[c].unique(), key=_natural_key)]

    chosen = df[all_but(None)]
    intensity, columns = None, [DATASET_COL, *common]
    if q.metabolite:
        intensity, chosen = _add_intensity(q, chosen, names)
        if intensity.get("found"):
            columns.append(INTENSITY_COL)
            numeric[INTENSITY_COL] = None
    if q.sort == "dataset" or q.sort in common or (q.sort == "intensity" and INTENSITY_COL in columns):
        col = {"dataset": DATASET_COL, "intensity": INTENSITY_COL}.get(q.sort, q.sort)
        if col == INTENSITY_COL:
            key = None
        elif col in numeric:
            key = lambda s: pd.to_numeric(s, errors="coerce")
        else:
            key = lambda s: s.str.lower()
        chosen = chosen.sort_values(col, key=key, ascending=not q.desc, kind="stable", na_position="last")

    points = None
    point_columns = [c for c in dict.fromkeys(q.point_columns) if c in common]
    if q.points:
        coords = {n: _coordinates(n, parquet_path(DATA_DIR / n, "metadata").stat().st_mtime) for n in names}
        count = len(chosen)
        filenames = chosen[sample_col].tolist() if sample_col else [""] * count
        intensities = chosen[INTENSITY_COL].tolist() if INTENSITY_COL in columns else [None] * count
        extras = list(chosen[point_columns].itertuples(index=False, name=None)) if point_columns else [()] * count
        points = []
        for i, ds in enumerate(chosen[DATASET_COL].tolist()):
            c = coords[ds].get(filenames[i])
            if c:
                value = intensities[i]
                points.append([c[0], c[1], names.index(ds), filenames[i],
                               None if value is None or value != value else float(value), *extras[i]])

    per_dataset = chosen[DATASET_COL].value_counts()
    return {
        "datasets": [{"dataset_name": n, "samples": len(f), "selected": n in names,
                      "matching": int(per_dataset.get(n, 0)) if n in names else None}
                     for n, f in available.items()],
        "sample_column": sample_col,
        "categories": [{**cat, "active": c in masks} for c, cat in categories.items()],
        "ignored_filters": [c for c in q.filters if c not in categories],
        "total": len(chosen),
        "columns": ["dataset", *common, *(["intensity"] if INTENSITY_COL in columns else [])],
        "metabolite": intensity,
        "points": points,
        "point_columns": point_columns if q.points else [],
        "selected_datasets": names,
        "frame": chosen[columns],
    }


def _add_intensity(q: SampleQuery, chosen: pd.DataFrame, names: list[str]) -> tuple[dict, pd.DataFrame]:
    """Each sample's intensity of the chosen feature: 0 if not detected, missing for a
    sample of another dataset (or one the feature table lacks)."""
    ref = q.metabolite
    index = feature_index(ref.dataset) if ref.dataset in names and "filename" in chosen.columns else None
    pos = index["position"].get(ref.metabolite) if index else None
    if pos is None:
        return {"dataset": ref.dataset, "metabolite": ref.metabolite, "found": False}, chosen
    row = index["intensities"].getrow(pos)
    values = dict(zip((index["samples"][i] for i in row.indices), row.data.tolist()))
    measured = (chosen[DATASET_COL] == ref.dataset) & chosen["filename"].isin(index["sample_pos"])
    value = pd.Series(np.nan, index=chosen.index)
    value[measured] = chosen.loc[measured, "filename"].map(lambda f: values.get(f, 0.0))
    chosen = chosen.assign(**{INTENSITY_COL: value})
    if q.detected_only:
        chosen = chosen[value > 0]
        value = value[value > 0]
    found = value[value > 0]
    feat = index["features"].iloc[pos]
    return {"dataset": ref.dataset, "metabolite": ref.metabolite, "found": True,
            "row_id": feat["row_id"], "mz": _num(feat["mz"]), "rt": _num(feat["rt"]),
            "annotation": feat["annotation"] or None,
            "measured": int(measured.sum()), "detected": len(found),
            "min": _num(found.min()) if len(found) else None, "max": _num(found.max()) if len(found) else None}, chosen


def _num(v):
    return None if v is None or v != v else float(v)


def _pick_datasets(wanted: list[str] | None, available) -> list[str]:
    """The datasets named in `wanted` (all of `available` if none), in `available`'s order;
    404 for a name it lacks."""
    unknown = [n for n in wanted or [] if n not in available]
    if unknown:
        raise HTTPException(404, f"No dataset named {', '.join(map(repr, unknown))}.")
    return [n for n in available if not wanted or n in wanted]


@app.get("/api/samples")
def list_samples(
    dataset: list[str] | None = Query(None, description="only these datasets (repeat for several); default: all"),
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
):
    """Every sample of the saved datasets, unfiltered: one object per metadata row, with
    its `dataset` and that dataset's own metadata columns (datasets' columns differ).
    By dataset, then by sample name (`filename`) in natural order. To filter them, use
    POST /api/samples/search."""
    available = _sample_datasets()
    names = _pick_datasets(dataset, available)
    total = sum(len(available[n]) for n in names)
    out, skip = [], offset
    for n in names:
        md = available[n]
        if skip >= len(md):
            skip -= len(md)
            continue
        if "filename" in md.columns:
            md = md.iloc[sorted(range(len(md)), key=lambda i: _natural_key(md["filename"].iat[i]))]
        page = md.iloc[skip: skip + limit - len(out)]
        out.extend({"dataset": n, **row} for row in page.to_dict("records"))
        skip = 0
        if len(out) >= limit:
            break
    return {"total": total, "offset": offset, "samples": out}


@app.post("/api/samples/search")
def query_samples(q: SampleQuery):
    """Samples (metadata rows) of the chosen datasets, filtered by metadata category.

    The categories are the metadata columns that every chosen dataset has (all of one
    dataset's columns when just one is chosen), plus the sample name (`filename`), whose
    values are the individual samples. A category is filtered by picking
    `values` (at most 100 distinct values; each comes with the number of samples it would
    leave given the other filters), a `min`/`max` (numeric) or `contains` (other text).
    Filters on columns the chosen datasets don't share are ignored and listed in
    `ignored_filters`. Returns a page of the matching samples.

    With `metabolite` ({dataset, metabolite}, from /api/metabolites or its /search), each sample gets
    its `intensity` of that feature (0 = not detected; null for other datasets' samples),
    and `metabolite` in the reply has the detected count and min/max intensity.
    `points: true` adds [lat, lon, dataset index (in `selected_datasets`), filename,
    intensity, then the values of `point_columns`] for every matching sample with coordinates."""
    r = _filter_samples(q)
    page = r.pop("frame").iloc[q.offset: q.offset + q.limit]
    return {**r, "offset": q.offset, "rows": json_rows(page)}


class MetaboliteSearch(BaseModel):
    samples: SampleQuery = Field(default_factory=SampleQuery)  # as POST /api/samples/search; default: every sample
    row_id: str = ""                    # substring of the row ID; empty = any
    # m/z: a number matches within mz_tolerance of it. Typed text also matches every m/z
    # that starts with it: "301" matches 301.0000 to 301.9999, "301.1" 301.1000 to 301.1999.
    mz: float | str | None = None
    mz_tolerance: float = Field(10, gt=0)
    mz_unit: Literal["ppm", "da"] = "ppm"
    # retention time (minutes, as the feature table): "5" matches 5.00 to 5.99, "5.2" 5.20 to
    # 5.29, and "5-6" is a range
    rt: str = ""
    rt_min: float | None = None         # retention time window
    rt_max: float | None = None
    annotation: str = ""                # substring of the annotation name, case-insensitive
    annotated_only: bool = False
    offset: int = Field(0, ge=0)        # of the metabolites (`samples` pages its own)
    limit: int = Field(100, ge=1, le=1000)


def _dataset_names() -> list[str]:
    """Every saved dataset the public may see, by name."""
    return sorted((i.parent.name for i in DATA_DIR.glob("*/info.json")
                   if not i.parent.name.startswith(".") and not visibility.is_hidden(i.parent.name)),
                  key=str.lower)


@app.get("/api/metabolites")
def list_metabolites(
    dataset: list[str] | None = Query(None, description="only these datasets (repeat for several); default: all"),
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
):
    """Every feature (metabolite) of the saved datasets, unfiltered: `row_id`, `mz`, `rt`,
    `annotation`, and `detected` of the dataset's `measured` samples. By dataset, then by
    row ID. Datasets whose feature table can't be matched to their metadata's samples are
    listed in `datasets_without_features`. To filter them, use POST /api/metabolites/search."""
    names = _pick_datasets(dataset, _dataset_names())
    indexes, without = {}, []
    for n in names:
        index = feature_index(n)
        if index is None:
            without.append(n)
        else:
            indexes[n] = index
    total = sum(len(i["features"]) for i in indexes.values())
    out, skip = [], offset
    for n, index in indexes.items():
        size = len(index["features"])
        if skip >= size:
            skip -= size
            continue
        positions = index["order"][skip: skip + limit - len(out)]
        feats = index["features"].iloc[positions]
        for pos, f in zip(positions.tolist(), feats.itertuples(index=False)):
            out.append({"dataset": n, "metabolite": f.metabolite, "row_id": f.row_id,
                        "mz": _num(f.mz), "rt": _num(f.rt), "annotation": f.annotation or None,
                        "detected": int(index["detected_count"][pos]), "measured": len(index["samples"])})
        skip = 0
        if len(out) >= limit:
            break
    return {"total": total, "offset": offset, "datasets_without_features": without, "metabolites": out}


NUMBER_RE = re.compile(r"\d+(\.\d*)?|\.\d+")


def _number(text: str, field: str) -> float:
    if not NUMBER_RE.fullmatch(text):
        raise HTTPException(422, f"Type a number for {field}, like 301 or 301.14.")
    return float(text)


def _starts_with(values: pd.Series, text: str, field: str) -> np.ndarray:
    """The values that start with the typed number: "5" matches 5 to 5.999..., "5.2" 5.2 to 5.2999..."""
    low = _number(text, field)
    decimals = len(text.split(".")[1]) if "." in text else 0
    high = low + 10 ** -decimals
    tiny = 1e-9  # so a stored 5.19999999 still counts as 5.2
    return ((values >= low - tiny) & (values < high - tiny)).to_numpy()


def _rt_matches(values: pd.Series, text: str) -> np.ndarray:
    """A typed retention time: "5", "5.2", or a range "5-6"."""
    parts = [part.strip() for part in re.split(r"[-–]", text)]
    if len(parts) == 2:
        low, high = _number(parts[0], "RT"), _number(parts[1], "RT")
        return ((values >= low) & (values <= high)).to_numpy()
    return _starts_with(values, text, "RT")


@app.post("/api/metabolites/search")
def search_metabolites(q: MetaboliteSearch):
    """Features (metabolites) detected in the samples `samples` (a POST /api/samples/search
    body; only its dataset, search and filter fields count) keeps, matching
    `row_id` (substring), `mz` (within `mz_tolerance` ppm or Da, as `mz_unit`; as text, also
    every m/z that starts with it), `rt` (text: "5", "5.2" or "5-6"), `rt_min`/`rt_max`
    (retention time window) and `annotation` (substring, case-insensitive); unset = any.
    Most widely detected first: `detected` of the `measured` filtered samples, with the
    highest intensity among them. Searches every dataset's features (of the datasets
    chosen); page through them all with `offset` and `limit`. Pass one's `dataset` and
    `metabolite` to /api/samples/search as `metabolite` for every sample's intensity."""
    mz_text = q.mz.strip() if isinstance(q.mz, str) else ""
    mz = _number(mz_text, "m/z") if mz_text else q.mz if isinstance(q.mz, float) else None
    rt_text = q.rt.strip()
    r = _filter_samples(q.samples.model_copy(update={"metabolite": None, "points": False, "sort": None}))
    chosen = r["frame"]
    matches, measured, without, allowed_by_dataset = [], {}, [], {}
    for name in r["selected_datasets"]:
        index = feature_index(name)
        if index is None:
            without.append(name)
            continue
        allowed = _allowed(index, chosen.loc[chosen[DATASET_COL] == name, "filename"]) \
            if "filename" in chosen.columns else np.zeros(0, bool)
        if not allowed.any():
            continue
        measured[name] = int(allowed.sum())
        allowed_by_dataset[name] = allowed
        counts = index["detected"] @ allowed.astype(np.int32)
        mask = counts > 0
        feats = index["features"]
        if q.row_id.strip():
            mask &= index["search"]["row_id"].str.contains(q.row_id.strip().lower(), regex=False).to_numpy()
        if mz is not None:
            tol = mz * q.mz_tolerance / 1e6 if q.mz_unit == "ppm" else q.mz_tolerance
            close = ((feats["mz"] - mz).abs() <= tol).to_numpy()   # NaN m/z: never
            mask &= close | _starts_with(feats["mz"], mz_text, "m/z") if mz_text else close
        if rt_text:
            mask &= _rt_matches(feats["rt"], rt_text)
        if q.rt_min is not None:
            mask &= (feats["rt"] >= q.rt_min).to_numpy()
        if q.rt_max is not None:
            mask &= (feats["rt"] <= q.rt_max).to_numpy()
        if q.annotation.strip():
            mask &= index["search"]["annotation"].str.contains(q.annotation.strip().lower(), regex=False).to_numpy()
        if q.annotated_only:
            mask &= (index["features"]["annotation"] != "").to_numpy()
        positions = np.flatnonzero(mask)
        names = index["features"]["metabolite"].to_numpy()[positions]
        matches.extend(zip(counts[positions].tolist(), names.tolist(), [name] * len(positions),
                           positions.tolist()))
    matches.sort(key=lambda m: (-m[0], m[1]))

    out = []
    for count, metabolite, name, pos in matches[q.offset: q.offset + q.limit]:
        index = feature_index(name)
        allowed = allowed_by_dataset[name]
        row = index["intensities"].getrow(pos)
        values = row.data[allowed[row.indices]]
        feat = index["features"].iloc[pos]
        out.append({"dataset": name, "metabolite": metabolite, "row_id": feat["row_id"],
                    "mz": _num(feat["mz"]), "rt": _num(feat["rt"]), "annotation": feat["annotation"] or None,
                    "detected": count, "measured": measured[name],
                    "max_intensity": float(values.max()) if len(values) else None})
    return {"total": len(matches), "offset": q.offset, "samples": r["total"], "measured": measured,
            "datasets_without_features": without, "metabolites": out}


@app.get("/api/samples/metadata")
def sample_metadata(
    dataset: str = Query(..., description="the sample's dataset"),
    sample: str = Query(..., description="the sample's filename, as in its metadata"),
):
    """One sample's metadata: every column of its dataset's metadata table an admin hasn't
    hidden ("" = no value)."""
    path = parquet_path(public_dataset_dir(dataset), "metadata")
    if not path.exists():
        raise HTTPException(404, f"Dataset '{dataset}' has no metadata table.")
    md = _metadata_frame(str(path), path.stat().st_mtime)
    rows = md[md["filename"] == sample] if "filename" in md.columns else md.iloc[0:0]
    if rows.empty:
        raise HTTPException(404, f"{dataset} has no sample '{sample}'.")
    hidden = set(visibility.hidden_columns(dataset))
    metadata = {column: value for column, value in rows.iloc[0].to_dict().items() if column not in hidden}
    return {"dataset": dataset, "sample": sample, "metadata": metadata}


@app.get("/api/samples/metabolites")
def sample_metabolites(
    dataset: str = Query(..., description="the sample's dataset"),
    sample: str = Query(..., description="the sample's filename, as in its metadata"),
    search: str = Query("", description="only features whose name or annotation contains this text (any case)"),
    offset: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=1000),
):
    """The features (metabolites) detected in one sample, most intense first: `metabolite`,
    `row_id`, `mz`, `rt`, `annotation` and the sample's `intensity`. Read straight from the
    dataset's intensity matrix, so it is quick even for a sample with many features.
    `total` counts every feature detected in the sample, `matching` those the search keeps;
    `metabolites` is the page of matching features from `offset`."""
    public_dataset_dir(dataset)
    index = feature_index(dataset)
    if index is None:
        raise HTTPException(422, f"{dataset} has no feature intensities matched to its metadata's samples.")
    column = index["sample_pos"].get(sample)
    if column is None:
        raise HTTPException(404, f"{dataset} has no sample '{sample}' in its feature table.")
    detected = index["intensities"][:, column].tocoo()
    order = np.argsort(-detected.data, kind="stable")
    positions, intensities = detected.row[order], detected.data[order]
    total = len(positions)
    text = search.strip().lower()
    if text:
        feats = index["features"].iloc[positions]
        keep = (feats["metabolite"].str.lower().str.contains(text, regex=False)
                | feats["annotation"].str.lower().str.contains(text, regex=False)).to_numpy()
        positions, intensities = positions[keep], intensities[keep]
    matching = len(positions)
    page = slice(offset, offset + limit)
    feats = index["features"].iloc[positions[page]]
    metabolites = [{"metabolite": f.metabolite, "row_id": f.row_id, "mz": _num(f.mz), "rt": _num(f.rt),
                    "annotation": f.annotation or None, "intensity": float(value)}
                   for f, value in zip(feats.itertuples(index=False), intensities[page])]
    # JSONResponse skips FastAPI's generic encoder, which is slow for a page of many features
    return JSONResponse({"dataset": dataset, "sample": sample, "total": total, "matching": matching,
                         "offset": offset, "metabolites": metabolites})


# ---- Statistics dashboard ------------------------------------------------------
# The four analyses (stats.py), each run here. For the dashboard the result also comes
# with its figures, tables, summary and caveats (report.py).

_stats_lock = threading.Lock()
_distance_cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_result_cache: "OrderedDict[tuple, stats.Result]" = OrderedDict()


def cached(cache: OrderedDict, key, compute, size: int):
    """cache[key], calculated with compute() if missing; keeps the `size` most recently used."""
    with _stats_lock:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    value = compute()
    with _stats_lock:
        cache[key] = value
        while len(cache) > size:
            cache.popitem(last=False)
    return value


@lru_cache(maxsize=8)
def _dataset_view(name: str, mtimes: tuple, hidden_columns: tuple = ()) -> stats.DatasetView:
    """The dataset for the statistics, without the metadata columns in hidden_columns."""
    index = feature_index(name)
    if index is None:
        raise HTTPException(422, f"{name} has no feature intensities matched to its metadata's samples.")
    path = parquet_path(DATA_DIR / name, "metadata")
    md = _metadata_frame(str(path), path.stat().st_mtime).drop_duplicates("filename")
    md = md.drop(columns=[c for c in hidden_columns if c in md.columns])
    md = md.set_index(md["filename"].to_numpy()).loc[index["samples"]]
    md.index.name = None
    return stats.DatasetView(name=name, md=md, samples=index["samples"], intensities=index["intensities"],
                             features=index["features"], position=index["position"],
                             annotations=parquet_path(DATA_DIR / name, "annotations"))


def stats_view(name: str) -> stats.DatasetView:
    """A dataset the public may see, as the statistics use it: without its hidden columns."""
    public_dataset_dir(name)
    return _dataset_view(name, _mtimes(name), tuple(visibility.hidden_columns(name)))


@lru_cache(maxsize=8)
def _formula_base(name: str, mtimes: tuple, include_msbuddy: bool) -> dict:
    return stats.formula_features(_dataset_view(name, mtimes), include_msbuddy)


def _column_or_422(view: stats.DatasetView, column: str) -> str:
    if column not in stats.grouping_columns(view.md):
        raise HTTPException(422, f"'{column}' is not a metadata column of {view.name}.")
    return column


# stats.CLASS_COLUMNS
ClassColumn = Literal["superclass", "class", "subclass",
                      "npclassifier_superclass", "npclassifier_class", "npclassifier_pathway"]


class BoxplotParams(BaseModel):
    dataset: str
    metabolite: str                       # the feature table's `metabolite` (from /api/metabolites[/search])
    group_by: str                         # metadata column: one box per value
    groups: list[str] | None = None       # its values to keep ("" = no value); default: all
    samples: list[str] | None = None      # sample filenames to keep; default: all


class PcoaParams(BaseModel):
    dataset: str
    distance_metric: Literal[stats.METRICS] = "braycurtis"
    attribute: str | None = None          # metadata column to filter by; default: the first one
    categories: list[str] | None = None   # its values to keep; default: all (samples without a value are left out)
    samples: list[str] | None = None      # sample filenames to keep; default: all
    color_by: str | None = None           # groups for colour and PERMANOVA; default: attribute
    x_axis: str = Field("PC1", pattern=r"^PC([1-9]|10)$")
    y_axis: str = Field("PC2", pattern=r"^PC([1-9]|10)$")


class FormulaParams(BaseModel):
    dataset: str
    show_msbuddy: bool = False            # include MSBuddy formulas (predicted from m/z alone)
    color_by: ClassColumn = "superclass"
    filter_by: ClassColumn = "superclass"
    categories: list[str] | None = None   # filter_by values to keep; default: all
    search: str = ""                      # in feature ID, formula, compound name or CANOPUS class


def _run_boxplot(p: BoxplotParams) -> stats.Result:
    view = stats_view(p.dataset)
    return stats.boxplot(view, p.metabolite, _column_or_422(view, p.group_by), p.groups, p.samples)


def _run_pcoa(p: PcoaParams) -> stats.Result:
    view = stats_view(p.dataset)
    attribute = _column_or_422(view, p.attribute) if p.attribute else (stats.grouping_columns(view.md) or [None])[0]
    if attribute is None:
        raise HTTPException(422, f"{p.dataset}'s metadata has no columns to group by.")
    mtimes = _mtimes(p.dataset)

    def distances(samples: tuple, metric: str):
        cols = [view.md.index.get_loc(s) for s in samples]
        return cached(_distance_cache, (p.dataset, mtimes, metric, samples),
                    lambda: stats.distance_matrix(view.intensities[:, cols], metric), 4)

    return stats.pcoa_permanova(view, p.distance_metric, attribute, p.categories, p.samples,
                                _column_or_422(view, p.color_by) if p.color_by else None,
                                p.x_axis, p.y_axis, distances)


def _run_formula(test: str, p: FormulaParams) -> stats.Result:
    view = stats_view(p.dataset)
    base = _formula_base(p.dataset, _mtimes(p.dataset), p.show_msbuddy)
    return stats.formula_plot(test, view, base, p.show_msbuddy, p.color_by, p.filter_by, p.categories, p.search)


def _run(test: str, params: BaseModel) -> stats.Result:
    if test == "boxplot":
        return _run_boxplot(params)
    if test == "pcoa":
        return _run_pcoa(params)
    return _run_formula(test, params)


def run_test(test: str, params: BaseModel) -> stats.Result:
    public_dataset_dir(params.dataset)  # before the cache: a result from before it was hidden isn't served
    key = (test, params.model_dump_json(), _mtimes(params.dataset), tuple(visibility.hidden_columns(params.dataset)))
    res = cached(_result_cache, key, lambda: _run(test, params), 32)
    res.params = params.model_dump()
    return res


def _plain(v):
    """NumPy numbers to Python ones; NaN and infinity to None."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        return None
    return v


def _table_json(df: pd.DataFrame) -> dict:
    return {"columns": [str(c) for c in df.columns], "row_count": len(df), "rows": json_rows(df)}


def envelope(res: stats.Result) -> dict:
    """The result as JSON: summary, tables, groups and warnings."""
    out = {"test": res.test, "dataset": res.dataset, "params": res.params, "summary": res.summary,
           "warnings": res.warnings, "groups": res.groups,
           "tables": {n: _table_json(df) for n, df in res.tables.items()}}
    return json.loads(json.dumps(_plain(out), default=str))


def stats_output(test: str, params: BaseModel, with_report: bool) -> dict:
    res = run_test(test, params)
    out = envelope(res)
    if with_report:
        out["report"] = json.loads(json.dumps(_plain(report.build(res)), default=str))
    return out


WITH_REPORT = Query(False, description="also return `report`: the dashboard's figures, "
                                       "tables, summary and caveats (report.py)")


# ---- Statistics jobs: an analysis running in its own thread, for the progress bar ----

JOB_KEEP_SECONDS = 600       # a finished job's result is kept this long
JOB_UNWATCHED_SECONDS = 60   # a running job nobody has asked about for this long is stopped


class StatsJob:
    def __init__(self, test: str):
        self.test = test
        self.progress = progress.Progress()
        self.state = "running"   # running, done, failed or stopped
        self.result = None
        self.error = None        # {"status", "detail"}
        self.finished = None
        self.last_asked = time.monotonic()

    def as_json(self, job_id: str) -> dict:
        out = {"job": job_id, "test": self.test, "state": self.state, "progress": self.progress.snapshot()}
        if self.state == "done":
            out["progress"].update(fraction=1.0, seconds_left=0)
            out["result"] = self.result
        if self.error:
            out["error"] = self.error
        return out


stats_jobs: dict[str, StatsJob] = {}
stats_jobs_lock = threading.Lock()


def _run_job(job: StatsJob, test: str, params: BaseModel, with_report: bool):
    progress.use(job.progress)
    try:
        job.result = stats_output(test, params, with_report)
        job.state = "done"
    except progress.Stopped:
        job.state = "stopped"
    except HTTPException as e:
        job.error = {"status": e.status_code, "detail": e.detail}
        job.state = "failed"
    except Exception as e:
        traceback.print_exc()
        job.error = {"status": 500, "detail": f"The calculation failed: {e}"}
        job.state = "failed"
    finally:
        job.finished = time.monotonic()
        progress.use(None)


def _tidy_jobs():
    now = time.monotonic()
    with stats_jobs_lock:
        for job_id, job in list(stats_jobs.items()):
            if job.finished and now - job.finished > JOB_KEEP_SECONDS:
                del stats_jobs[job_id]
            elif not job.finished and now - job.last_asked > JOB_UNWATCHED_SECONDS:
                job.progress.stop_requested = True   # the page was closed


def start_stats_job(test: str, params: BaseModel, with_report: bool) -> dict:
    public_dataset_dir(params.dataset)   # an unknown dataset fails here, not in the job
    _tidy_jobs()
    job_id, job = secrets.token_urlsafe(12), StatsJob(test)
    with stats_jobs_lock:
        stats_jobs[job_id] = job
    threading.Thread(target=_run_job, args=(job, test, params, with_report), daemon=True).start()
    return job.as_json(job_id)


def _job_or_404(job_id: str) -> StatsJob:
    _tidy_jobs()
    with stats_jobs_lock:
        job = stats_jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"No such job (finished jobs are kept for {JOB_KEEP_SECONDS // 60} minutes).")
    job.last_asked = time.monotonic()
    return job


@app.get("/api/stats/jobs/{job_id}", tags=["statistics"])
def stats_job(job_id: str):
    """A statistics job: `state` (running, done, failed, stopped), `progress` (the current
    `step`, the `fraction` done, the `seconds_left` expected and the seconds `elapsed`),
    and when done, `result`; when failed, `error` ({status, detail})."""
    return JSONResponse(_job_or_404(job_id).as_json(job_id))


@app.delete("/api/stats/jobs/{job_id}", tags=["statistics"], status_code=204)
def stop_stats_job(job_id: str):
    """Stop a running statistics job (at its next progress update)."""
    _job_or_404(job_id).progress.stop_requested = True
    return Response(status_code=204)


# The route descriptions shown in /docs
FULL_RESULT = ("The full result: summary, tables, groups, warnings; no sign-in needed. With "
               "`with_report=true`, also the figures, tables, summary and caveats the dashboard "
               "shows, all calculated here.")
AS_JOB = ("as a job: returns its ID at once. Ask GET /api/stats/jobs/{job} for its progress "
          "and, when it is done, the same result as POST /api/stats/")
BOXPLOT_DOC = "Metabolite box plot: one feature's intensity per group, with Mann-Whitney U / Kruskal-Wallis"
PCOA_DOC = "PCoA of a sample distance matrix, with PERMANOVA"
VANKREVELEN_DOC = ("Van Krevelen diagram (O/C vs H/C) of the 1,000 most intense features with a "
                   "molecular formula")
NOSC_DOC = "Carbon oxidation state (NOSC) of the 1,000 most intense features with a molecular formula"


@app.post("/api/stats/boxplot", tags=["statistics"], description=f"{BOXPLOT_DOC}. {FULL_RESULT}")
def stats_boxplot(params: BoxplotParams, with_report: bool = WITH_REPORT):
    return stats_output("boxplot", params, with_report)


@app.post("/api/stats/boxplot/jobs", tags=["statistics"], status_code=202,
          description=f"{BOXPLOT_DOC}, {AS_JOB}boxplot.")
def stats_boxplot_job(params: BoxplotParams, with_report: bool = WITH_REPORT):
    return start_stats_job("boxplot", params, with_report)


@app.post("/api/stats/pcoa", tags=["statistics"], description=f"{PCOA_DOC}. {FULL_RESULT}")
def stats_pcoa(params: PcoaParams, with_report: bool = WITH_REPORT):
    return stats_output("pcoa", params, with_report)


@app.post("/api/stats/pcoa/jobs", tags=["statistics"], status_code=202,
          description=f"{PCOA_DOC}, {AS_JOB}pcoa.")
def stats_pcoa_job(params: PcoaParams, with_report: bool = WITH_REPORT):
    return start_stats_job("pcoa", params, with_report)


@app.post("/api/stats/vankrevelen", tags=["statistics"],
          description=f"{VANKREVELEN_DOC}. {FULL_RESULT}")
def stats_vankrevelen(params: FormulaParams, with_report: bool = WITH_REPORT):
    return stats_output("vankrevelen", params, with_report)


@app.post("/api/stats/vankrevelen/jobs", tags=["statistics"], status_code=202,
          description=f"{VANKREVELEN_DOC}, {AS_JOB}vankrevelen.")
def stats_vankrevelen_job(params: FormulaParams, with_report: bool = WITH_REPORT):
    return start_stats_job("vankrevelen", params, with_report)


@app.post("/api/stats/nosc", tags=["statistics"], description=f"{NOSC_DOC}. {FULL_RESULT}")
def stats_nosc(params: FormulaParams, with_report: bool = WITH_REPORT):
    return stats_output("nosc", params, with_report)


@app.post("/api/stats/nosc/jobs", tags=["statistics"], status_code=202,
          description=f"{NOSC_DOC}, {AS_JOB}nosc.")
def stats_nosc_job(params: FormulaParams, with_report: bool = WITH_REPORT):
    return start_stats_job("nosc", params, with_report)


@app.get("/api/stats/options", tags=["statistics"])
def stats_options(dataset: str, show_msbuddy: bool = False):
    """What the dashboard's forms offer for one dataset: its samples; each metadata column with
    at most OPTIONS_VALUES_MAX (200) distinct values, as its `values` and each sample's value (`codes`,
    an index into `values`); the distance metrics; and the compound classes of the Van Krevelen /
    NOSC features."""
    view = stats_view(dataset)
    columns = {}
    for c in stats.grouping_columns(view.md):
        codes, values = pd.factorize(view.md[c])
        if len(values) <= OPTIONS_VALUES_MAX:
            order = sorted(range(len(values)), key=lambda i: _natural_key(values[i]))
            remap = np.empty(len(values), dtype=np.int64)
            remap[order] = np.arange(len(values))
            columns[c] = {"values": [values[i] for i in order], "codes": remap[codes].tolist()}
    base = _formula_base(dataset, _mtimes(dataset), show_msbuddy)
    rows = base["rows"]
    class_columns = {}
    for c in stats.CLASS_COLUMNS:
        counts = rows[c].value_counts().to_dict() if len(rows) else {}
        most_first = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        class_columns[c] = [{"value": value, "count": int(n)} for value, n in most_first]
    return {"dataset": dataset, "samples": view.samples, "columns": columns,
            "distance_metrics": list(stats.METRICS),
            "class_columns": class_columns,
            "formula_features": {"total_features": base["total_features"], "annotated_features": base["annotated_features"],
                                 "top_features": len(rows)}}


class NewDataset(BaseModel):
    task_id: str
    dataset_name: str


class DatasetEdit(BaseModel):
    dataset_name: str | None = None
    task_id: str | None = None
    hidden: bool | None = None                # hide the whole dataset from the public
    hidden_columns: list[str] | None = None   # metadata columns to hide from the public (not filename)


def _valid(check, value: str) -> str:
    try:
        check(value)
    except ImportFailed as e:
        raise HTTPException(422, str(e)) from e
    return value


@app.post("/api/datasets", status_code=202, dependencies=[Depends(auth.require_signed_in_admin)])
def add_dataset(new: NewDataset):
    """Add a dataset from a GNPS2 FBMN or Everything Bagel task. The workflow is read from
    the task. The import runs in the background: watch its status in GET /api/datasets."""
    name = _valid(check_name, new.dataset_name.strip())
    task_id = _valid(check_task_id, new.task_id.strip())
    with imports_lock:
        if (DATA_DIR / name).exists() or imports.get(name, {}).get("status") == "importing":
            raise HTTPException(409, f"A dataset named '{name}' already exists.")
        start_import(name, task_id)
    return {"dataset_name": name, "task_id": task_id, "status": "importing"}


@app.post("/api/datasets/upload", status_code=202, dependencies=[Depends(auth.require_signed_in_admin)])
def upload_dataset(
    dataset_name: str = Form(...),
    features: UploadFile = File(..., description="feature table"),
    metadata: UploadFile = File(..., description="sample metadata, with filename, latitude and longitude columns"),
    annotations: UploadFile | None = File(None, description="library matches (optional)"),
):
    """Add a dataset from its tables as files: csv, tsv, txt (tab-separated), xlsx or parquet.
    The feature table needs a `metabolite` column or GNPS's `row ID`, `row m/z` and
    `row retention time` columns, with one column per sample; the metadata needs `filename`
    and latitude and longitude columns. The files are converted in the background: watch
    the status in GET /api/datasets."""
    name = _valid(check_name, dataset_name.strip())
    files = {"features": features, "metadata": metadata}
    if annotations is not None and annotations.filename:
        files["annotations"] = annotations
    types = {}
    for table, f in files.items():
        try:
            types[table] = check_file_type(f.filename)
        except ImportFailed as e:
            raise HTTPException(422, str(e)) from e
    with imports_lock:
        if (DATA_DIR / name).exists() or imports.get(name, {}).get("status") == "importing":
            raise HTTPException(409, f"A dataset named '{name}' already exists.")
        imports[name] = {"task_id": None, "status": "importing", "step": "Receiving files"}
    folder = upload_folder(name)
    try:
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        for table, f in files.items():
            with open(folder / f"{table}{types[table]}", "wb") as out:
                shutil.copyfileobj(f.file, out, 1 << 20)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        with imports_lock:
            imports.pop(name, None)
        raise
    with imports_lock:
        start_import(name, None)
    return {"dataset_name": name, "task_id": None, "status": "importing"}


@app.patch("/api/datasets/{name}", dependencies=[Depends(auth.require_signed_in_admin)])
def edit_dataset(name: str, edit: DatasetEdit):
    """Rename a dataset (`dataset_name`), re-import it from another GNPS2 task (`task_id`,
    in the background; the current tables stay until the new ones are ready), hide it from
    the public or show it again (`hidden`), and/or choose which metadata columns the public
    doesn't see (`hidden_columns`, the full list; `filename` is always shown). Hidden
    datasets and columns stay hidden after a re-import."""
    folder = dataset_dir(name)
    if edit.hidden_columns is not None:
        metadata = parquet_path(folder, "metadata")
        known = set(_parquet_info(str(metadata), metadata.stat().st_mtime)[1]) if metadata.exists() else set()
        unknown = [c for c in edit.hidden_columns if c not in known]
        if unknown:
            raise HTTPException(422, f"{name} has no metadata column {', '.join(map(repr, unknown))}.")
        if set(edit.hidden_columns) & visibility.ALWAYS_SHOWN:
            raise HTTPException(422, "The sample name (filename) is always shown.")
    new_name = _valid(check_name, (edit.dataset_name or name).strip())
    task_id = _valid(check_task_id, edit.task_id.strip()) if edit.task_id else None
    with imports_lock:
        if imports.get(name, {}).get("status") == "importing":
            raise HTTPException(409, f"'{name}' is being imported; wait until that finishes.")
        if new_name != name:
            if (DATA_DIR / new_name).exists() or new_name in imports:
                raise HTTPException(409, f"A dataset named '{new_name}' already exists.")
            rename_dataset(name, new_name)
            imports.pop(name, None)  # a failed re-import's message belongs to the old name
            clear_caches()
        if edit.hidden is not None or edit.hidden_columns is not None:
            visibility.save(new_name, edit.hidden, edit.hidden_columns)
        info = json.loads((DATA_DIR / new_name / "info.json").read_text())
        if task_id and task_id != info.get("task_id"):
            start_import(new_name, task_id)
            return {"dataset_name": new_name, "status": "importing"}
    return {"dataset_name": new_name, "status": "ready"}


@app.delete("/api/datasets/{name}", status_code=204, dependencies=[Depends(auth.require_signed_in_admin)])
def remove_dataset(name: str):
    """Delete a dataset and its tables, or clear a failed import."""
    with imports_lock:
        job = imports.get(name)
        if job and job["status"] == "importing":
            raise HTTPException(409, f"'{name}' is being imported; wait until that finishes.")
        exists = re.fullmatch(r"[A-Za-z0-9_-]+", name) and (DATA_DIR / name / "info.json").exists()
        if not exists and not job:
            raise HTTPException(404, f"Dataset '{name}' not found.")
        imports.pop(name, None)
        if exists:
            delete_dataset(name)
    clear_caches()
    return Response(status_code=204)


@app.delete("/api/imports/failed", status_code=204, dependencies=[Depends(auth.require_signed_in_admin)])
def clear_failed_imports():
    """Clear every failed import: a dataset whose first import failed leaves the list,
    and a dataset whose new import failed is listed as ready again."""
    with imports_lock:
        for name in [name for name, job in imports.items() if job["status"] == "failed"]:
            imports.pop(name)
    return Response(status_code=204)


threading.Thread(target=warm_feature_indexes, daemon=True).start()
