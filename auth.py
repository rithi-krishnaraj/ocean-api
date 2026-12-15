"""
Sign-in for adding, editing and deleting datasets. Only two people can sign in:
rithi1203 and daniel. Their passwords are set in the .env file (not in git):
RITHI1203_PASSWORD and DANIEL_PASSWORD. Someone whose password isn't set can't sign in.

    POST   /api/auth/login        {"username", "password"}: returns this API's own token
    GET    /api/auth/me           who the token belongs to
    POST   /api/auth/logout       signs out (the token stops working)

Later requests send `Authorization: Bearer <token>`. Reading data needs no sign-in.

Tokens are signed (HMAC) with AUTH_SECRET, or a random secret kept in data/.auth-secret,
so they survive restarts and `--reload`. They last TOKEN_DAYS days (default 7).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from tables import DATA_DIR

TOKEN_DAYS = float(os.environ.get("TOKEN_DAYS", "7"))

PASSWORDS = {
    "rithi1203": os.environ.get("RITHI1203_PASSWORD", ""),
    "daniel": os.environ.get("DANIEL_PASSWORD", ""),
}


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


# ---- Password check ----------------------------------------------------------------

def check_password(username: str, password: str) -> bool:
    expected = PASSWORDS.get(username)
    return bool(expected) and hmac.compare_digest(password.encode(), expected.encode())


def is_admin(username: str) -> bool:
    return username in PASSWORDS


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
    """The signed-in admin's username; None if no token was sent."""
    if creds is None:
        return None
    claims = read_token(creds.credentials)
    if claims is None:
        raise HTTPException(401, "Your sign-in has expired; sign in again.",
                            headers={"WWW-Authenticate": "Bearer"})
    if not is_admin(claims["u"]):
        raise HTTPException(403, f"{claims['u']} isn't an admin of this portal.")
    return claims["u"]


def viewer_is_admin(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> bool:
    """For public routes that show admins a little more (hidden datasets): True for a
    signed-in admin. Never refuses: a missing, expired or unknown token just means the public."""
    claims = read_token(creds.credentials) if creds else None
    return claims is not None and is_admin(claims["u"])


def require_signed_in_admin(username: str | None = Depends(signed_in_admin)) -> str:
    """A signed-in admin; 401 if no token was sent."""
    if username is None:
        raise HTTPException(401, "Adding, editing and deleting datasets needs a sign-in "
                                 "(POST /api/auth/login).",
                            headers={"WWW-Authenticate": "Bearer"})
    return username


# ---- Endpoints ---------------------------------------------------------------------

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginBody(BaseModel):
    username: str = Field(..., description="rithi1203 or daniel")
    password: str


@router.post("/login")
def login(body: LoginBody):
    """Sign in. Returns a bearer token for adding, editing and deleting datasets."""
    username = body.username.strip().lower()
    if not check_password(username, body.password):
        time.sleep(1)  # slow down password guessing
        raise HTTPException(401, "Username or password is incorrect.")
    token, expires = make_token(username)
    return {"token": token, "token_type": "bearer", "username": username,
            "expires_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(expires))}


@router.get("/me")
def me(username: str | None = Depends(signed_in_admin)):
    """Who the token belongs to (`username` is null when no token is sent)."""
    return {"username": username, "admin": username is not None}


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
