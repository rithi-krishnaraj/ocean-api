"""
Sign-in with GNPS2 accounts, for adding, editing and deleting datasets, and the owners
and admins who may do so (admins.py).

    POST   /api/auth/login        {"username", "password"}: checked with GNPS2's own sign-in
                                  (ai.gnps2.org /login, then /me). The password is passed through
                                  once and never stored or logged. Returns this API's own token.
    GET    /api/auth/me           who the token belongs to
    POST   /api/auth/logout       signs out (the token stops working)

    GET    /api/admins            every admin (owners included), and the owners  (admins)
    POST   /api/admins            {"username"}: make a GNPS2 user an admin (owners only)
    DELETE /api/admins/{username} remove an admin                        (owners only)

Later requests send `Authorization: Bearer <token>`. Being a GNPS2 user is not enough: the
account must be an owner (OCEAN_OWNERS) or an admin. Owners add and remove admins; owners
and admins add, edit and delete datasets. An admin who is removed can't use their token
any more. Reading data needs no sign-in.

Tokens are signed (HMAC) with AUTH_SECRET, or a random secret kept in data/.auth-secret,
so they survive restarts and `--reload`. They last TOKEN_DAYS days (default 7).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import http.cookiejar
import json
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.request

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

import admins
from tables import DATA_DIR

GNPS2_AUTH_URL = os.environ.get("GNPS2_AUTH_URL", "https://ai.gnps2.org").rstrip("/")
TOKEN_DAYS = float(os.environ.get("TOKEN_DAYS", "7"))
USERNAME_RE = re.compile(r"[A-Za-z0-9_.@+-]{1,128}")


def _load_secret() -> bytes:
    if os.environ.get("AUTH_SECRET"):
        return os.environ["AUTH_SECRET"].encode()
    path = DATA_DIR / ".auth-secret"
    DATA_DIR.mkdir(exist_ok=True)
    try:
        return path.read_bytes().strip()
    except FileNotFoundError:
        secret = secrets.token_urlsafe(32).encode()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(secret)
        return secret


SECRET = _load_secret()
_revoked: dict[str, float] = {}  # token id -> expiry; signed-out tokens (forgotten on restart)
_revoked_lock = threading.Lock()


# ---- GNPS2 password check ----------------------------------------------------------

class BadCredentials(Exception):
    pass


def _find_username(obj) -> str | None:
    """The account name in GNPS2's /me reply (tolerates a nested {"user": {...}})."""
    if isinstance(obj, dict):
        for key in ("username", "user_name", "login", "user"):
            v = obj.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()
        for v in obj.values():
            found = _find_username(v) if isinstance(v, dict) else None
            if found:
                return found
    return None


def gnps2_check_password(username: str, password: str) -> str:
    """The GNPS2 username if the password is right; BadCredentials if not;
    HTTPException(502) if GNPS2 can't be reached."""
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    headers = {"content-type": "application/json", "User-Agent": "ocean-portal-api"}

    def call(method: str, path: str, body: dict | None = None):
        req = urllib.request.Request(f"{GNPS2_AUTH_URL}{path}", method=method, headers=headers,
                                     data=json.dumps(body).encode() if body is not None else None)
        with opener.open(req, timeout=20) as resp:
            text = resp.read()
            return json.loads(text) if text else {}

    try:
        call("POST", "/login", {"username": username, "password": password})
        me = call("GET", "/me")
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 401, 403, 422):
            raise BadCredentials() from None
        raise HTTPException(502, f"GNPS2 sign-in failed ({exc.code}); try again later.") from None
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise HTTPException(502, f"Could not reach GNPS2 to check the password: {exc}") from None
    finally:
        if len(jar):  # end the GNPS2 session we opened; it was only needed to check the password
            try:
                call("POST", "/logout", {})
            except Exception:
                pass
    return (_find_username(me) or username).strip()


# ---- Tokens ------------------------------------------------------------------------

def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def make_token(username: str) -> tuple[str, float]:
    expires = time.time() + TOKEN_DAYS * 86400
    body = _b64(json.dumps({"u": username, "exp": int(expires), "id": secrets.token_urlsafe(9)}).encode())
    sig = _b64(hmac.new(SECRET, body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}", expires


def read_token(token: str) -> dict | None:
    try:
        body, sig = token.split(".")
        good = _b64(hmac.new(SECRET, body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, good):
            return None
        claims = json.loads(_unb64(body))
    except (ValueError, TypeError):
        return None
    if claims.get("exp", 0) < time.time() or claims.get("id") in _revoked:
        return None
    return claims


_bearer = HTTPBearer(auto_error=False, description="Token from POST /api/auth/login")


def signed_in_admin(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> str | None:
    """The signed-in admin's GNPS2 username; None if no token was sent."""
    if creds is None:
        return None
    claims = read_token(creds.credentials)
    if claims is None:
        raise HTTPException(401, "Your sign-in has expired; sign in with GNPS2 again.",
                            headers={"WWW-Authenticate": "Bearer"})
    if not admins.is_admin(claims["u"]):
        raise HTTPException(403, f"{claims['u']} isn't an admin of this portal.")
    return claims["u"]


def viewer_is_admin(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> bool:
    """For public routes that show admins a little more (hidden datasets): True for a
    signed-in admin. Never refuses: a missing, expired or unknown token just means the public."""
    claims = read_token(creds.credentials) if creds else None
    return claims is not None and admins.is_admin(claims["u"])


def require_signed_in_admin(username: str | None = Depends(signed_in_admin)) -> str:
    """A signed-in admin; 401 if no token was sent."""
    if username is None:
        raise HTTPException(401, "This needs an admin's GNPS2 sign-in (POST /api/auth/login).",
                            headers={"WWW-Authenticate": "Bearer"})
    return username


def require_owner(username: str = Depends(require_signed_in_admin)) -> str:
    """A signed-in owner; 403 for an admin who isn't one."""
    if not admins.is_owner(username):
        raise HTTPException(403, "Only an owner can add or remove admins.")
    return username


# ---- Endpoints ---------------------------------------------------------------------

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginBody(BaseModel):
    username: str = Field(..., description="GNPS2 username")
    password: str = Field(..., description="GNPS2 password (checked by GNPS2, never stored)")


@router.post("/login")
def login(body: LoginBody):
    """Sign in with a GNPS2 account. Returns a bearer token for adding, editing and deleting
    datasets. The account must be one of the portal's admins (GET /api/admins)."""
    name = body.username.strip()
    if not USERNAME_RE.fullmatch(name) or not body.password:
        raise HTTPException(422, "Give a GNPS2 username and password.")
    try:
        username = gnps2_check_password(name, body.password).lower()
    except BadCredentials:
        time.sleep(1)  # slow down password guessing
        raise HTTPException(401, "GNPS2 username or password is incorrect.") from None
    if not admins.is_admin(username):
        raise HTTPException(403, f"Signed in to GNPS2 as {username}, but {username} isn't an admin of "
                                 "this portal; an admin can add them.")
    token, expires = make_token(username)
    return {"token": token, "token_type": "bearer", "username": username, "owner": admins.is_owner(username),
            "expires_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(expires))}


@router.get("/me")
def me(username: str | None = Depends(signed_in_admin)):
    """Who the token belongs to (`username` is null when no token is sent)."""
    return {"username": username, "admin": username is not None,
            "owner": username is not None and admins.is_owner(username)}


@router.post("/logout")
def logout(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)):
    """Sign out: this token stops working."""
    claims = read_token(creds.credentials) if creds else None
    if claims:
        with _revoked_lock:
            now = time.time()
            for k in [k for k, exp in _revoked.items() if exp < now]:
                del _revoked[k]
            _revoked[claims["id"]] = claims["exp"]
    return {"signed_out": claims["u"] if claims else None}


# ---- Admins ------------------------------------------------------------------------

admins_router = APIRouter(prefix="/api/admins", tags=["auth"])


class NewAdmin(BaseModel):
    username: str = Field(..., description="GNPS2 username")


@admins_router.get("")
def list_admins(_: str = Depends(require_signed_in_admin)):
    """Every admin by GNPS2 username, owners included (owners are admins), and which of
    them are owners (set in OCEAN_OWNERS; only they can add and remove admins)."""
    return {"admins": admins.list_admins(), "owners": admins.OWNERS}


@admins_router.post("", status_code=201)
def add_admin(body: NewAdmin, by: str = Depends(require_owner)):
    """Make a GNPS2 user an admin: they can then sign in and add, edit and delete datasets.
    The name isn't checked with GNPS2, so spell it as they sign in."""
    name = body.username.strip()
    if not USERNAME_RE.fullmatch(name):
        raise HTTPException(422, "Give a GNPS2 username (letters, digits and _ . @ + -).")
    try:
        added = admins.add_admin(name)
    except admins.IsOwner:
        raise HTTPException(409, f"{name.lower()} is an owner, which includes being an admin.") from None
    if not added:
        raise HTTPException(409, f"{name.lower()} is already an admin.")
    return {"username": name.lower(), "added_by": by, "admins": admins.list_admins(), "owners": admins.OWNERS}


@admins_router.delete("/{username}", status_code=204)
def remove_admin(username: str, _: str = Depends(require_owner)):
    """Remove an admin. Their sign-in stops working at once. Owners can't be removed here;
    they are set in OCEAN_OWNERS."""
    try:
        removed = admins.remove_admin(username)
    except admins.IsOwner:
        raise HTTPException(409, f"{username.lower()} is an owner; owners are set in the server's settings "
                                 "(OCEAN_OWNERS).") from None
    if not removed:
        raise HTTPException(404, f"{username.lower()} isn't an admin.")
    return Response(status_code=204)
