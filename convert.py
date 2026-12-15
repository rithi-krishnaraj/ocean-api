"""
Rewrite datasets' Parquet tables in row groups of tables.ROW_GROUP_ROWS rows, so the API
reads only the part of a large table a page shows. Imports already save tables this way;
this is for datasets imported before that. It also adds the `metabolite` column
(tables.add_metabolite_column) to feature tables imported without one. It streams, one
row group at a time, so even tables too large for memory are converted. Tables already in
row groups are skipped.

    python convert.py                  every dataset in data/
    python convert.py <name> ...       just these datasets

`make convert` runs this (`make convert ARGS="<name> ..."` for some datasets).
"""
import sys
import time

from tables import DATA_DIR, TABLES, add_metabolite_column, parquet_path, rechunk_parquet


def main(names: list[str]) -> None:
    folders = ([DATA_DIR / n for n in names] if names else
               sorted(p.parent for p in DATA_DIR.glob("*/info.json") if not p.parent.name.startswith(".")))
    for folder in folders:
        if not (folder / "info.json").exists():
            sys.exit(f"No dataset '{folder.name}' in {DATA_DIR}")
        start = time.perf_counter()
        done = []
        for table in TABLES:
            path = parquet_path(folder, table)
            if path.exists() and rechunk_parquet(path):
                done.append(table)
        if parquet_path(folder, "features").exists() and \
                add_metabolite_column(parquet_path(folder, "features"), parquet_path(folder, "annotations")):
            done.append("metabolite column")
        took = time.perf_counter() - start
        print(f"{folder.name}: " + (f"converted {', '.join(done)} ({took:.1f}s)" if done else "up to date"))


if __name__ == "__main__":
    main(sys.argv[1:])
