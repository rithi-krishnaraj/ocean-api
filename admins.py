"""
Who may change the portal.

Owners are set in the server's settings: OCEAN_OWNERS (comma-separated GNPS2 usernames;
default rithi1203,daniel). They can't be changed through the API. Owners add and remove
admins, and can do everything an admin can.

Admins may add, edit and delete datasets. They are kept in data/.admins.json, so changes
survive restarts. The first time, the list is filled from OCEAN_ADMINS (comma-separated;
default none); after that, OCEAN_ADMINS is not read again.

Usernames are kept lower-case, as auth.py signs them in.
"""
import json
import os
import threading

from tables import DATA_DIR

ADMINS_FILE = DATA_DIR / ".admins.json"
_lock = threading.Lock()


def _names(setting: str, default: str) -> list[str]:
    names = os.environ.get(setting, default).split(",")
    return sorted({name.strip().lower() for name in names if name.strip()})


OWNERS = _names("OCEAN_OWNERS", "rithi1203,daniel")


class IsOwner(Exception):
    """Owners are set in OCEAN_OWNERS, not in the admin list."""


def _save(admins: list[str]) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    temporary = ADMINS_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps({"admins": sorted(admins)}, indent=2))
    temporary.replace(ADMINS_FILE)  # all at once, so a reader never sees half a file


def _read() -> list[str]:
    """The admins who aren't owners (as saved in the file); the caller holds _lock."""
    if not ADMINS_FILE.exists():
        _save(_names("OCEAN_ADMINS", ""))
    return [name for name in json.loads(ADMINS_FILE.read_text())["admins"] if name not in OWNERS]


def list_admins() -> list[str]:
    """Every admin: the owners first (owners are admins), then the others."""
    with _lock:
        return [*OWNERS, *_read()]


def is_owner(username: str) -> bool:
    return username.lower() in OWNERS


def is_admin(username: str) -> bool:
    """Owners are admins too."""
    return username.lower() in list_admins()


def add_admin(username: str) -> bool:
    """Adds an admin; False if they already are one; IsOwner for an owner."""
    name = username.lower()
    if name in OWNERS:
        raise IsOwner()
    with _lock:
        admins = _read()
        if name in admins:
            return False
        _save([*admins, name])
    return True


def remove_admin(username: str) -> bool:
    """Removes an admin; False if they aren't one; IsOwner for an owner."""
    name = username.lower()
    if name in OWNERS:
        raise IsOwner()
    with _lock:
        admins = _read()
        if name not in admins:
            return False
        _save([a for a in admins if a != name])
    return True
