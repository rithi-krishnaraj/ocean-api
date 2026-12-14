"""
What admins hide from the public: whole datasets, and metadata columns of a dataset.
Kept in each dataset's info.json (`hidden`, `hidden_columns`), so they move with a rename
and importer.py keeps them on a new import. A new dataset is shown, with every column.

Hidden datasets and columns are left out of every public route (map, samples, metabolites,
statistics, tables). Signed-in admins still see them in the dataset list and settings.
The sample name (`filename`) can't be hidden; the map needs it.
"""
import json
import threading

from tables import DATA_DIR

ALWAYS_SHOWN = {"filename"}
_lock = threading.Lock()


def _info(name: str) -> dict:
    try:
        return json.loads((DATA_DIR / name / "info.json").read_text())
    except (OSError, ValueError):
        return {}


def is_hidden(name: str) -> bool:
    return bool(_info(name).get("hidden", False))


def hidden_columns(name: str) -> list[str]:
    return [c for c in _info(name).get("hidden_columns", []) if c not in ALWAYS_SHOWN]


def save(name: str, hidden: bool | None = None, columns_to_hide: list[str] | None = None) -> None:
    """Changes what is hidden of a dataset; None leaves that setting as it is."""
    path = DATA_DIR / name / "info.json"
    with _lock:
        info = json.loads(path.read_text())
        if hidden is not None:
            info["hidden"] = hidden
        if columns_to_hide is not None:
            info["hidden_columns"] = sorted(set(columns_to_hide) - ALWAYS_SHOWN)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(info) + "\n")
        temporary.replace(path)  # all at once, so a reader never sees half a file
