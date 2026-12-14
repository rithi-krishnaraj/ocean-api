"""
A dataset's tables: converting them to Parquet in chunks when a dataset is imported
(importer.py), and where the API (app.py) finds them.

Each dataset is a folder data/<name>/ with info.json and features.parquet,
metadata.parquet and annotations.parquet (metadata and annotations only if the GNPS task
had them). With Parquet the API reads row and column counts from the file's header, and
only the columns and row groups a page shows, so even a 300 MB feature table loads in a
fraction of a second.

Tables are converted chunk by chunk, so no table is ever held in memory whole: the
downloaded CSV/TSV is parsed one block at a time (pyarrow's streaming CSV reader) and each
block is written out as row groups of ROW_GROUP_ROWS rows. Re-chunking an older dataset's
Parquet (convert.py) streams the same way.
"""
import os
import re
from pathlib import Path
from typing import Optional

import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
from pandas._libs.parsers import STR_NA_VALUES

DATA_DIR = Path(__file__).parent / "data"

TABLES = ("features", "metadata", "annotations")

# Rows per Parquet row group (the unit the API reads a page from); fewer for very wide
# tables, so a row group stays under ROW_GROUP_BYTES in memory.
ROW_GROUP_ROWS = 10_000
ROW_GROUP_BYTES = 128 << 20
# CSV bytes parsed at a time (pyarrow parses a few blocks in parallel). On the Ocean
# FBMN feature table (2,453 columns), 16 MB peaks at ~1 GB of memory, 64 MB at ~1.7 GB,
# whatever the file's size. Column types are inferred from the first block; later
# blocks that don't fit are handled by csv_to_parquet.
CSV_BLOCK_SIZE = 16 << 20


def parquet_path(folder: Path, table: str) -> Path:
    return folder / f"{table}.parquet"


def _is_unnamed(name: str) -> bool:
    """Columns made by trailing tabs: dropped when saving."""
    return name == "" or name.startswith("Unnamed:")


def _column_names(columns) -> list[str]:
    """Column names as unique strings (a repeated name gets .1, .2, … as pandas does)."""
    names, seen = [], {}
    for c in map(str, columns):
        name = c
        while name in seen:
            seen[c] += 1
            name = f"{c}.{seen[c]}"
        seen[name] = 0
        names.append(name)
    return names


class _TypeChange(Exception):
    """A column's later rows don't fit the type inferred from the first block."""

    def __init__(self, column: str, value: str):
        self.column, self.value = column, value


_CONVERSION_ERROR = re.compile(r"In CSV column #(\d+): CSV conversion error to \w+: invalid value '(.*)'", re.S)


def _write_csv_chunks(src: Path, dest: Path, sep: str, column_types: dict) -> tuple[int, int, int, int]:
    """One pass of csv_to_parquet. Returns (rows, columns, long rows skipped, short rows skipped)."""
    skipped = {"long": 0, "short": 0}

    def bad_row(row) -> str:
        skipped["long" if row.actual_columns > row.expected_columns else "short"] += 1
        return "skip"

    reader = pa_csv.open_csv(
        src,
        read_options=pa_csv.ReadOptions(block_size=CSV_BLOCK_SIZE),
        parse_options=pa_csv.ParseOptions(delimiter=sep, invalid_row_handler=bad_row),
        convert_options=pa_csv.ConvertOptions(null_values=sorted(STR_NA_VALUES), strings_can_be_null=True,
                                              column_types=column_types),
    )
    names = reader.schema.names
    keep = [i for i, n in enumerate(names) if not _is_unnamed(n)]
    # all-empty columns (type null) are stored as float, as pandas reads them
    types = [pa.float64() if pa.types.is_null(reader.schema.field(i).type) else reader.schema.field(i).type
             for i in keep]
    schema = pa.schema(list(zip(_column_names(names[i] for i in keep), types)))

    rows = 0
    pending: list[pa.RecordBatch] = []  # batches not yet written: up to one row group
    with pq.ParquetWriter(dest, schema) as writer:
        def flush():
            if pending:
                writer.write_table(pa.Table.from_batches(pending, schema), row_group_size=ROW_GROUP_ROWS)
                pending.clear()

        while True:
            try:
                batch = reader.read_next_batch()
            except StopIteration:
                break
            except pa.ArrowInvalid as e:
                m = _CONVERSION_ERROR.search(str(e))
                if not m:
                    raise
                raise _TypeChange(names[int(m.group(1))], m.group(2)) from e
            arrays = [batch.column(i).cast(t) for i, t in zip(keep, types)]
            pending.append(pa.RecordBatch.from_arrays(arrays, schema=schema))
            rows += batch.num_rows
            if sum(b.num_rows for b in pending) >= ROW_GROUP_ROWS or \
                    sum(b.nbytes for b in pending) >= ROW_GROUP_BYTES:
                flush()
        flush()
    return rows, len(keep), skipped["long"], skipped["short"]


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def _pad_short_rows(src: Path, dest: Path, sep: str) -> None:
    """Copy a delimited file line by line, padding rows with fewer fields than the
    header with empty ones (as pandas reads them)."""
    with open(src, encoding="utf-8", errors="replace", newline="") as fin, \
            open(dest, "w", encoding="utf-8", newline="") as fout:
        header = fin.readline()
        fout.write(header)
        width = header.count(sep) + 1
        for line in fin:
            body = line.rstrip("\r\n")
            missing = width - (body.count(sep) + 1)
            fout.write(body + sep * missing + line[len(body):] if missing > 0 and body else line)


def csv_to_parquet(src: Path, dest: Path, sep: str) -> tuple[int, int, int]:
    """Convert a CSV/TSV file to Parquet in chunks. Returns (rows, columns, rows skipped).

    Column types come from the file's first block. If a later block doesn't fit (text in
    a number column, decimals in an integer column, values in a column empty so far), that
    column is widened (to float if the value is a number, else to text) and the file is
    converted again. Rows with more fields than the header are skipped; rows with fewer
    are padded with empty fields, as pandas' tolerant parser does.
    """
    column_types: dict[str, pa.DataType] = {}
    tmp = dest.with_name(dest.name + ".tmp")
    padded = src.with_name(src.name + ".padded")
    source = src
    try:
        while True:
            try:
                rows, cols, long_rows, short_rows = _write_csv_chunks(source, tmp, sep, column_types)
            except _TypeChange as change:
                current = column_types.get(change.column)
                if current is None and _is_number(change.value):
                    column_types[change.column] = pa.float64()
                elif current != pa.string():
                    column_types[change.column] = pa.string()
                else:
                    raise  # already text: not a type problem
                continue
            if short_rows and source is src:
                _pad_short_rows(src, padded, sep)
                source = padded
                continue
            os.replace(tmp, dest)
            return rows, cols, long_rows + short_rows
    finally:
        tmp.unlink(missing_ok=True)
        padded.unlink(missing_ok=True)


def rechunk_parquet(path: Path) -> bool:
    """Rewrite a Parquet file in row groups of ROW_GROUP_ROWS, streaming. Returns False
    if it already is."""
    f = pq.ParquetFile(path)
    if all(f.metadata.row_group(i).num_rows <= ROW_GROUP_ROWS for i in range(f.num_row_groups)):
        return False
    tmp = path.with_name(path.name + ".tmp")
    try:
        with pq.ParquetWriter(tmp, f.schema_arrow) as writer:
            for batch in f.iter_batches(batch_size=ROW_GROUP_ROWS):
                writer.write_batch(batch)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return True


def table_shape_on_disk(path: Path) -> Optional[tuple[int, int]]:
    """(rows, columns) of a saved table, or None if there is none."""
    if not path.exists():
        return None
    f = pq.ParquetFile(path)
    return f.metadata.num_rows, len(f.schema_arrow.names)


# ---- The metabolite column ----------------------------------------------------

METABOLITE_COL = "metabolite"
FEATURE_KEY_COLS = ("row ID", "row m/z", "row retention time")
# Everything Bagel library matches name these query_scan and NAME (the old portal's
# EB_ANNOTATION_COLUMN_MAP renamed them to #Scan# and Compound_Name)
ANNOTATION_ID_COLS = ("#Scan#", "row ID", "row_id", "query_scan")
ANNOTATION_NAME_COLS = ("Compound_Name", "compound_name", "NAME")


def compound_names(annotations: Path) -> dict[str, str]:
    """Annotation table: feature row ID -> compound name (the first, if several)."""
    if not annotations.exists():
        return {}
    names = pq.ParquetFile(annotations).schema_arrow.names
    id_col = next((c for c in ANNOTATION_ID_COLS if c in names), None)
    name_col = next((c for c in ANNOTATION_NAME_COLS if c in names), None)
    if not id_col or not name_col:
        return {}
    an = pq.read_table(annotations, columns=[id_col, name_col]).to_pandas()
    an[id_col] = an[id_col].map(_row_id)
    an[name_col] = an[name_col].astype("string").str.strip()
    an = an[an[name_col].notna() & (an[name_col] != "")].drop_duplicates(id_col)
    return dict(zip(an[id_col], an[name_col]))


def _row_id(v) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def add_metabolite_column(features: Path, annotations: Path) -> bool:
    """Put a `metabolite` column first in the feature table: "rowID_mz_rt", with
    "&Compound_Name" appended for an annotated feature (m/z to 4 decimals, RT to 2, as
    the portal and FBMN-STATS name features). Streams one row group at a time and keeps
the row groups. Returns
    False if the table already has one or lacks the row ID / m/z / RT columns."""
    f = pq.ParquetFile(features)
    names = f.schema_arrow.names
    if METABOLITE_COL in names or not all(c in names for c in FEATURE_KEY_COLS):
        return False
    compounds = compound_names(annotations)
    schema = pa.schema([pa.field(METABOLITE_COL, pa.string()), *f.schema_arrow])
    tmp = features.with_name(features.name + ".tmp")
    try:
        with pq.ParquetWriter(tmp, schema) as writer:
            for i in range(f.num_row_groups):  # keeps the row groups as they are
                batch = f.read_row_group(i)
                key = batch.select(list(FEATURE_KEY_COLS)).to_pandas()
                row_id = key["row ID"].map(_row_id)
                name = (row_id + "_" + key["row m/z"].astype(float).round(4).astype(str) +
                        "_" + key["row retention time"].astype(float).round(2).astype(str))
                compound = row_id.map(compounds)
                name = name.where(compound.isna(), name + "&" + compound.fillna(""))
                columns = [pa.array(name.tolist(), pa.string()), *batch.columns]
                writer.write_table(pa.Table.from_arrays(columns, schema=schema), row_group_size=batch.num_rows)
        os.replace(tmp, features)
    finally:
        tmp.unlink(missing_ok=True)
    return True
