"""
Import a GNPS task (FBMN or Everything Bagel) as a dataset; rename or delete datasets.

    python importer.py <task_id> [dataset_name]      (`make download` runs this)
    python importer.py --upload <dataset_name>       files uploaded to data/.upload-<dataset_name>/

The API runs the same commands when a dataset is added from the page, by task ID or by
uploading its tables (csv, tsv, txt, xlsx or parquet; see import_files).

Fetching follows ocean-metabolome-portal/backend/gnps_client.py (load_fbmn / load_eb):
  - each GNPS2 file is tried on gnps2.org, then beta.gnps2.org, then de.gnps2.org;
  - the workflow comes from the task's job_parameters.yaml; a task GNPS2 doesn't know is
    taken to be a GNPS1 FBMN task, and FBMN falls back to GNPS1 if GNPS2 has no feature table;
  - EB metadata is the file uploaded with the task, else the workflow's merged metadata;
  - the three tables download in parallel, each streamed to a file and then converted to
    Parquet in chunks (tables.csv_to_parquet), so a table never has to fit in memory;
    rows with too many fields are skipped and short rows padded, as pandas' tolerant
    parser does;
  - the feature table is required; so is metadata with latitude and longitude columns,
    found as the portal's validate_coordinates does (check_coordinates); annotations
    are optional. The coordinate columns found go in info.json (lat_col, lon_col).
The feature table then gets a `metabolite` column first: "rowID_mz_rt", plus
"&Compound_Name" when the annotation table names that feature (tables.add_metabolite_column).
Otherwise the tables are kept as GNPS made them (no EB column renames or dropped EB QC
columns, as the portal does).

The tables are downloaded and converted in data/.import-<name>/, which then replaces
data/<name>/ only once everything has worked. Progress goes to stdout, one line per step;
on failure the last line (stderr) says why.
"""
from __future__ import annotations

import io
import json
import posixpath
import re
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from tables import (DATA_DIR, FEATURE_KEY_COLS, METABOLITE_COL, ROW_GROUP_ROWS, TABLES,
                    add_metabolite_column, csv_to_parquet, parquet_path)


class ImportFailed(Exception):
    """An import, rename or delete that can't be done; the message says why."""


def step(message: str) -> None:
    print(message, flush=True)


# ---- Fetching from GNPS (as in ocean-metabolome-portal/backend/gnps_client.py) ----

DEFAULT_EXAMPLE_TASK_ID = "b661d12ba88745639664988329c1363e"  # a GNPS1 task

# GNPS servers reject Python's default User-Agent (HTTP 403).
HTTP_HEADERS = {"User-Agent": "ocean-metabolome-portal/2.0 (+https://ocean-metabolome-portal.org)"}
HTTP_TIMEOUT_S = 300

GNPS2_SERVERS = ["https://gnps2.org", "https://beta.gnps2.org", "https://de.gnps2.org"]
GNPS2_FBMN_FILES = {
    "features": ("nf_output/clustering/featuretable_reformated.csv", ","),
    "metadata": ("nf_output/metadata/merged_metadata.tsv", "\t"),
    "annotations": ("nf_output/library/merged_results_with_gnps.tsv", "\t"),
}
# Everything Bagel runs its own feature finding, so its outputs live under
# nf_output/feature_finding/ instead of FBMN's nf_output/clustering/.
GNPS2_EB_QUANT_TABLE_PATHS = ["nf_output/feature_finding/feature_finding_results/aligned_features.csv"]
GNPS2_EB_FEATURE_LIBRARY_PATHS = ["nf_output/feature_library_search/merged_feature_library_search_results.tsv"]
GNPS2_EB_METADATA_PATHS = ["nf_output/metadata/merged_metadata.tsv"]  # when no metadata file was uploaded
# Task parameters holding the uploaded metadata file; GNPS2 stores the upload in a task
# input folder named after the parameter.
GNPS2_METADATA_PARAMS = ["metadata_filename", "metadata_file"]
GNPS2_TASK_PARAMS_PATH = "job_parameters.yaml"

# GNPS2 workflow names (the task's "workflowname") -> this API's workflow labels
GNPS2_WORKFLOWS = {
    "feature_based_molecular_networking_workflow": "FBMN",
    "everything_bagel_workflow": "EB",
}

GNPS1_FBMN_URLS = {
    "features": ("https://proteomics2.ucsd.edu/ProteoSAFe/DownloadResultFile?task={task_id}&file=quantification_table_reformatted/&block=main", ","),
    "metadata": ("https://proteomics2.ucsd.edu/ProteoSAFe/DownloadResultFile?task={task_id}&file=metadata_merged/&block=main", "\t"),
    "annotations": ("https://proteomics2.ucsd.edu/ProteoSAFe/DownloadResultFile?task={task_id}&file=DB_result/&block=main", "\t"),
}

# Each table is saved as <folder>/<table>.parquet as it downloads; the loaders return
# "features" | "metadata" | "annotations" -> (rows, columns), or None for a table the task lacks.
Shape = tuple[int, int]
Shapes = dict[str, Optional[Shape]]


class _Progress(io.RawIOBase):
    """A download stream that prints how much has arrived, every 50 MB."""

    def __init__(self, response, label: str):
        self.response, self.label, self.got, self.shown = response, label, 0, 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        n = self.response.readinto(buffer) or 0
        self.got += n
        if self.got - self.shown >= 50 << 20:
            step(f"Downloading {self.label}… {self.got >> 20:,} MB")
            self.shown = self.got
        return n


def _fetch_table(url: str, sep: str, label: str, dest: Path) -> Shape:
    """Download a delimited file to disk (streamed, so memory use stays flat), then
    convert it to Parquet at dest in chunks. Returns the table's (rows, columns)."""
    raw = dest.with_name(dest.name + ".download")
    try:
        request = urllib.request.Request(url, headers=HTTP_HEADERS)
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response, open(raw, "wb") as f:
            shutil.copyfileobj(io.BufferedReader(_Progress(response, label), 1 << 20), f, 1 << 20)
        step(f"Converting {label} to Parquet")
        rows, cols, skipped = csv_to_parquet(raw, dest, sep)
        if skipped:
            step(f"Skipped {skipped:,} malformed rows in {label}")
        return rows, cols
    finally:
        raw.unlink(missing_ok=True)


def _gnps2_url(server: str, task_id: str, path: str) -> str:
    return f"{server}/resultfile?task={task_id}&file={quote(path, safe='')}"


def _read_gnps2_path(task_id: str, path: str, sep: str, label: str, dest: Path) -> Shape:
    """Download one task file, trying each GNPS2 server in turn."""
    errors = []
    for server in GNPS2_SERVERS:
        try:
            return _fetch_table(_gnps2_url(server, task_id, path), sep, label, dest)
        except Exception as exc:
            errors.append(f"{server}: {exc}")
    raise RuntimeError("; ".join(errors))


def _read_gnps2_first(task_id: str, paths: list[str], sep: str, label: str, dest: Path) -> Shape:
    """Download the first of several candidate task files that exists."""
    errors = []
    for path in paths:
        try:
            return _read_gnps2_path(task_id, path, sep, label, dest)
        except Exception as exc:
            errors.append(f"{path}: {exc}")
    raise RuntimeError("; ".join(errors))


def read_task_parameters(task_id: str) -> dict:
    """The task's launch parameters (job_parameters.yaml), or {} if no GNPS2 server has them."""
    for server in GNPS2_SERVERS:
        request = urllib.request.Request(_gnps2_url(server, task_id, GNPS2_TASK_PARAMS_PATH), headers=HTTP_HEADERS)
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
                params = yaml.safe_load(response.read())
        except Exception:
            continue
        if isinstance(params, dict):
            return params
    return {}


def _read_gnps2_metadata(task_id: str, params: dict, dest: Path) -> Shape:
    """Metadata uploaded with the task, falling back to the workflow's merged metadata."""
    for param in GNPS2_METADATA_PARAMS:
        value = str(params.get(param) or "").strip()
        if not value or value == "NO_FILE":
            continue
        path = f"{param}/{posixpath.basename(value)}"
        sep = "," if path.lower().endswith(".csv") else "\t"
        try:
            return _read_gnps2_path(task_id, path, sep, "metadata", dest)
        except Exception:
            pass
    return _read_gnps2_first(task_id, GNPS2_EB_METADATA_PATHS, "\t", "metadata", dest)


def _read_optional(read, *args) -> Optional[Shape]:
    """Metadata and library matches are optional: a failed download yields None (and no
    file; the last argument is where the table goes)."""
    try:
        return read(*args)
    except Exception:
        args[-1].unlink(missing_ok=True)
        return None


def _announce(future, label: str) -> None:
    """Print a line when one of the parallel downloads finishes."""
    def done(f):
        shape = None if f.exception() else f.result()
        if shape is None:
            step(f"No {label} in this task")
        else:
            step(f"Got {label} ({shape[0]:,} rows × {shape[1]:,} columns)")
    future.add_done_callback(done)


def _check_features(features: Shape, task_id: str) -> None:
    if features[0] == 0:
        raise ImportFailed(f"GNPS returned an empty feature table for task '{task_id}'.")


def _clear_tables(folder: Path) -> None:
    for table in TABLES:
        parquet_path(folder, table).unlink(missing_ok=True)


# ---- Coordinates (as in ocean-metabolome-portal/backend/data_processor.py) ------
# The portal maps every sample, so it only saves a dataset whose metadata has latitude
# and longitude columns (validate_coordinates). The same rule applies here.

# checked in order, first match wins
LAT_ALIASES = ["ATTRIBUTE_Latitude", "Latitude", "latitude", "lat", "LAT"]
LON_ALIASES = ["ATTRIBUTE_Longitude", "Longitude", "longitude", "lon", "long", "LON"]


def _find_coord_column(columns: list[str], aliases: list[str], kind: str) -> Optional[str]:
    """Find coordinate column by exact alias first, then relaxed ATTRIBUTE_* matching."""
    col_map = {str(c).strip(): str(c) for c in columns}
    lower_map = {k.lower(): v for k, v in col_map.items()}

    for alias in aliases:
        found = lower_map.get(str(alias).strip().lower())
        if found is not None:
            return found

    # Accept common variants like ATTRIBUTE_Latitude_WGS84 or ATTRIBUTE_GPS_Longitude.
    token = "latitude" if kind == "lat" else "longitude"
    short_token = "lat" if kind == "lat" else "lon"
    for original in columns:
        c = str(original).strip().lower()
        if c.startswith("attribute_") and (token in c or short_token in c):
            return str(original)

    # Final fallback: any column mentioning latitude/longitude tokens.
    for original in columns:
        c = str(original).strip().lower()
        if token in c:
            return str(original)
    for original in columns:
        c = str(original).strip().lower()
        if short_token in c:
            return str(original)

    return None


def validate_coordinates(md: Optional[pd.DataFrame]) -> tuple[bool, Optional[str], Optional[str]]:
    """Return (has_coords, lat_col_name, lon_col_name)."""
    if md is None or md.empty:
        return False, None, None

    cols = [str(c) for c in md.columns]
    lat_col = _find_coord_column(cols, LAT_ALIASES, "lat")
    lon_col = _find_coord_column(cols, LON_ALIASES, "lon")

    return (lat_col is not None and lon_col is not None), lat_col, lon_col


def check_coordinates(md: Optional[pd.DataFrame]) -> tuple[str, str]:
    """The metadata's (latitude, longitude) column names; ImportFailed (with the portal's
    message) if it has none."""
    has_coords, lat_col, lon_col = validate_coordinates(md)
    if not has_coords:
        raise ImportFailed("Dataset cannot be saved - metadata table does not include Latitude and Longitude columns")
    return lat_col, lon_col


def load_fbmn(task_id: str, folder: Path) -> tuple[Shapes, str]:
    """FBMN tables from GNPS2, falling back to GNPS1. Returns (shapes, "GNPS2" | "GNPS1")."""
    if task_id == DEFAULT_EXAMPLE_TASK_ID:
        return _load_gnps1_fbmn(task_id, folder), "GNPS1"
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {"features": pool.submit(_read_gnps2_path, task_id, *GNPS2_FBMN_FILES["features"],
                                           "feature table", parquet_path(folder, "features"))}
        for key in ("metadata", "annotations"):
            futures[key] = pool.submit(_read_optional, _read_gnps2_path, task_id, *GNPS2_FBMN_FILES[key],
                                       key, parquet_path(folder, key))
        for key, f in futures.items():
            _announce(f, key if key != "features" else "feature table")
    # (all three downloads have finished here, so none still writes into folder)
    try:
        features = futures["features"].result()
    except Exception as gnps2_exc:
        # GNPS1 task IDs are unknown to GNPS2 and fail there.
        step("Not on GNPS2; trying GNPS1")
        _clear_tables(folder)
        try:
            return _load_gnps1_fbmn(task_id, folder), "GNPS1"
        except Exception as gnps1_exc:
            raise ImportFailed(f"Could not load the feature table for task '{task_id}'. "
                               f"GNPS2: {gnps2_exc}. GNPS1: {gnps1_exc}") from gnps1_exc
    _check_features(features, task_id)
    return {"features": features, "metadata": futures["metadata"].result(),
            "annotations": futures["annotations"].result()}, "GNPS2"


def load_eb(task_id: str, params: dict, folder: Path) -> Shapes:
    """Everything Bagel tables from GNPS2 (EB is a GNPS2-only workflow)."""
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            "features": pool.submit(_read_gnps2_first, task_id, GNPS2_EB_QUANT_TABLE_PATHS, ",", "feature table",
                                    parquet_path(folder, "features")),
            "metadata": pool.submit(_read_optional, _read_gnps2_metadata, task_id, params,
                                    parquet_path(folder, "metadata")),
            "annotations": pool.submit(_read_optional, _read_gnps2_first, task_id, GNPS2_EB_FEATURE_LIBRARY_PATHS,
                                       "\t", "annotations", parquet_path(folder, "annotations")),
        }
        for key, f in futures.items():
            _announce(f, key if key != "features" else "feature table")
    try:
        features = futures["features"].result()
    except Exception as exc:
        raise ImportFailed(f"Could not load the Everything Bagel feature table for task '{task_id}'. {exc}") from exc
    _check_features(features, task_id)
    return {"features": features, "metadata": futures["metadata"].result(),
            "annotations": futures["annotations"].result()}


def _load_gnps1_fbmn(task_id: str, folder: Path) -> Shapes:
    """FBMN tables from GNPS1. The feature table is required."""
    urls = {key: (template.format(task_id=task_id), sep) for key, (template, sep) in GNPS1_FBMN_URLS.items()}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {"features": pool.submit(_fetch_table, *urls["features"], "feature table",
                                           parquet_path(folder, "features"))}
        for key in ("metadata", "annotations"):
            futures[key] = pool.submit(_read_optional, _fetch_table, *urls[key], key, parquet_path(folder, key))
        for key, f in futures.items():
            _announce(f, key if key != "features" else "feature table")
    shapes = {key: f.result() for key, f in futures.items()}
    _check_features(shapes["features"], task_id)
    return shapes


def fetch_task(task_id: str, folder: Path) -> tuple[Shapes, str, str]:
    """Download a task's tables into folder as Parquet. Returns (shapes, workflow
    "FBMN" | "EB", source "GNPS2" | "GNPS1")."""
    step(f"Reading task {task_id}")
    params = read_task_parameters(task_id)
    workflow_name = params.get("workflowname") or None
    if workflow_name is None:
        # GNPS2 doesn't know the task: a GNPS1 FBMN task (or a wrong ID; load_fbmn says so)
        step("Not on GNPS2; trying it as a GNPS1 FBMN task")
        try:
            return _load_gnps1_fbmn(task_id, folder), "FBMN", "GNPS1"
        except ImportFailed:
            raise
        except Exception as exc:
            raise ImportFailed(f"Task '{task_id}' is neither on GNPS2 nor a GNPS1 FBMN task; "
                               f"check the task ID. ({exc})") from exc
    workflow = GNPS2_WORKFLOWS.get(workflow_name)
    if workflow == "FBMN":
        step("Downloading FBMN tables")
        shapes, source = load_fbmn(task_id, folder)
        return shapes, "FBMN", source
    if workflow == "EB":
        step("Downloading Everything Bagel tables")
        return load_eb(task_id, params, folder), "EB", "GNPS2"
    raise ImportFailed(f"Task '{task_id}' is a GNPS2 '{workflow_name}' task, which can't be imported. "
                       "Use an FBMN or Everything Bagel task ID.")


# ---- Datasets in data/ ---------------------------------------------------------

def check_name(name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", name or ""):
        raise ImportFailed("A dataset name may only use letters, digits, _ and - (up to 100 characters).")


def check_task_id(task_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9]{1,64}", task_id or ""):
        raise ImportFailed("A GNPS task ID only has letters and digits.")


def _visibility(folder: Path) -> dict:
    """What admins chose to hide of a dataset being imported again (`hidden`,
    `hidden_columns`), so a new import keeps it; nothing for a new dataset."""
    try:
        old = json.loads((folder / "info.json").read_text())
    except (OSError, ValueError):
        return {}
    return {key: old[key] for key in ("hidden", "hidden_columns") if key in old}


def _save_dataset(staging: Path, name: str, info: dict) -> None:
    """Add the metabolite column, check the coordinates, write info.json and move the
    staging folder to data/<name>/, replacing that dataset if it exists."""
    step("Adding the metabolite column")
    add_metabolite_column(parquet_path(staging, "features"), parquet_path(staging, "annotations"))
    md_path = parquet_path(staging, "metadata")
    lat_col, lon_col = check_coordinates(pd.read_parquet(md_path) if md_path.exists() else None)

    folder, old = DATA_DIR / name, DATA_DIR / f".old-{name}"
    info = {"dataset_name": name, **info, "lat_col": lat_col, "lon_col": lon_col,
            **_visibility(folder)}
    (staging / "info.json").write_text(json.dumps(info) + "\n")

    if folder.exists():
        shutil.rmtree(old, ignore_errors=True)
        folder.rename(old)
    staging.rename(folder)
    shutil.rmtree(old, ignore_errors=True)


def import_dataset(task_id: str, name: str) -> None:
    """Fetch a GNPS task into data/<name>/, replacing that dataset if it exists."""
    check_task_id(task_id)
    check_name(name)

    staging = DATA_DIR / f".import-{name}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        shapes, workflow, source = fetch_task(task_id, staging)
        _save_dataset(staging, name, {"workflow": workflow, "task_id": task_id, "source": source})
        step(f"Done: {name} ({workflow}, {source})")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# ---- Uploaded files ------------------------------------------------------------

UPLOAD_FILE_TYPES = (".csv", ".tsv", ".txt", ".xlsx", ".parquet")
FEATURE_NAME_ALIASES = ("metabolite", "feature name", "feature", "feature id")


def upload_folder(name: str) -> Path:
    """Where the API saves a dataset's uploaded files until they are converted."""
    return DATA_DIR / f".upload-{name}"


def check_file_type(filename: str) -> str:
    """The file's extension, if it is one that can be uploaded."""
    ext = Path(filename or "").suffix.lower()
    if ext not in UPLOAD_FILE_TYPES:
        raise ImportFailed(f"'{filename}' is not a table file. Use one of: {', '.join(UPLOAD_FILE_TYPES)}.")
    return ext


def _frame_to_parquet(df: pd.DataFrame, dest: Path) -> Shape:
    if df.index.name is not None:
        df = df.reset_index()
    df = df.loc[:, [not str(c).startswith("Unnamed:") for c in df.columns]]
    df.columns = [str(c) for c in df.columns]
    for column in df.columns:
        if df[column].dtype == object:
            df[column] = df[column].astype("string")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), dest, row_group_size=ROW_GROUP_ROWS)
    return df.shape


def file_to_parquet(src: Path, dest: Path, label: str) -> Shape:
    """Convert an uploaded csv, tsv, txt, xlsx or parquet file to Parquet at dest."""
    step(f"Converting {label} to Parquet")
    ext = src.suffix.lower()
    try:
        if ext == ".xlsx":
            return _frame_to_parquet(pd.read_excel(src), dest)
        if ext == ".parquet":
            return _frame_to_parquet(pd.read_parquet(src), dest)
        rows, cols, skipped = csv_to_parquet(src, dest, "," if ext == ".csv" else "\t")
    except Exception as exc:
        raise ImportFailed(f"Could not read the {label} file: {exc}") from exc
    if skipped:
        step(f"Skipped {skipped:,} malformed rows in {label}")
    return rows, cols


def _name_metabolite_column(features: Path) -> None:
    """Rename a feature-name column ("Feature Name", "feature id", ...) to `metabolite`."""
    columns = pq.ParquetFile(features).schema_arrow.names
    if METABOLITE_COL in columns or all(c in columns for c in FEATURE_KEY_COLS):
        return
    found = next((c for c in columns if c.strip().lower().replace("_", " ") in FEATURE_NAME_ALIASES), None)
    if found is None:
        raise ImportFailed("The feature table needs a 'metabolite' column, or the 'row ID', "
                           "'row m/z' and 'row retention time' columns GNPS and MZmine write.")
    table = pq.read_table(features)
    names = [METABOLITE_COL if c == found else c for c in table.column_names]
    table = table.rename_columns(names).set_column(names.index(METABOLITE_COL), METABOLITE_COL,
                                                   table.column(found).cast(pa.string()))
    pq.write_table(table, features, row_group_size=ROW_GROUP_ROWS)


def import_files(name: str) -> None:
    """Turn the files uploaded to data/.upload-<name>/ (features.<ext>, metadata.<ext> and
    optionally annotations.<ext>) into the dataset data/<name>/, replacing it if it exists."""
    check_name(name)
    uploads = upload_folder(name)
    staging = DATA_DIR / f".import-{name}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        labels = {"features": "feature table", "metadata": "metadata", "annotations": "annotations"}
        for table, label in labels.items():
            src = next((p for p in uploads.glob(f"{table}.*") if p.suffix.lower() in UPLOAD_FILE_TYPES), None)
            if src is None:
                if table != "annotations":
                    raise ImportFailed(f"No {label} file was uploaded.")
                continue
            rows, cols = file_to_parquet(src, parquet_path(staging, table), label)
            if rows == 0:
                raise ImportFailed(f"The {label} file has no rows.")
            step(f"Got {label} ({rows:,} rows × {cols:,} columns)")

        _name_metabolite_column(parquet_path(staging, "features"))
        if "filename" not in pq.ParquetFile(parquet_path(staging, "metadata")).schema_arrow.names:
            raise ImportFailed("The metadata needs a 'filename' column naming each sample.")
        _save_dataset(staging, name, {"workflow": None, "task_id": None, "source": "Upload"})
        step(f"Done: {name} (uploaded files)")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(uploads, ignore_errors=True)


def rename_dataset(old: str, new: str) -> None:
    check_name(new)
    src, dst = DATA_DIR / old, DATA_DIR / new
    if dst.exists():
        raise ImportFailed(f"A dataset named '{new}' already exists.")
    src.rename(dst)
    info = json.loads((dst / "info.json").read_text())
    info["dataset_name"] = new
    (dst / "info.json").write_text(json.dumps(info) + "\n")


def delete_dataset(name: str) -> None:
    check_name(name)
    shutil.rmtree(DATA_DIR / name)


def remove_leftovers() -> None:
    """Remove folders of imports that were cut off (e.g. by a restart)."""
    for p in [*DATA_DIR.glob(".import-*"), *DATA_DIR.glob(".old-*"), *DATA_DIR.glob(".upload-*")]:
        shutil.rmtree(p, ignore_errors=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not 1 <= len(args) <= 2:
        sys.exit(__doc__)
    try:
        if args[0] == "--upload" and len(args) == 2:
            import_files(args[1])
        else:
            import_dataset(args[0], args[1] if len(args) == 2 else args[0])
    except ImportFailed as e:
        sys.exit(" ".join(str(e).split()))  # one line: the API shows the last line
