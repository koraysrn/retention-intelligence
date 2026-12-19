"""API authentication and role authorization helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import time
from typing import Annotated

from fastapi import Cookie, Depends, Header, HTTPException
from pydantic import BaseModel

from src.config import settings

SESSION_COOKIE = "ri_session"
SESSION_TTL_SECONDS = settings.session_ttl_seconds
_VALID_ROLES = {"admin", "read"}


class SessionResponse(BaseModel):
    role: str


def hash_api_key(api_key: str) -> str:
    """Return the SHA-256 hex digest used for hashed API key configuration."""
    return hashlib.sha256(api_key.encode()).hexdigest()


def _hashed_key_entries() -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    for raw in settings.api_key_hashes.split(","):
        entry = raw.strip()
        if not entry:
            continue
        key_id, role, digest = entry.split(":")
        entries.append((key_id, role, digest.lower()))
    return entries


def _role_for_key(api_key: str | None) -> tuple[str, str] | None:
    """Resolve a raw API key to (role, key_id), supporting hashed rotation keys."""
    if not api_key:
        return None
    digest = hash_api_key(api_key)
    for key_id, role, expected in _hashed_key_entries():
        if hmac.compare_digest(digest, expected):
            return role, key_id
    if hmac.compare_digest(api_key, settings.api_key):
        return "admin", "legacy-admin"
    if hmac.compare_digest(api_key, settings.api_read_key):
        return "read", "legacy-read"
    return None


def _session_signature(role: str, key_id: str, issued_at: int) -> str:
    payload = f"{role}:{key_id}:{issued_at}".encode()
    return hmac.new(settings.session_secret.encode(), payload, hashlib.sha256).hexdigest()


def _create_session_token(role: str, key_id: str = "session") -> str:
    issued_at = int(time.time())
    signature = _session_signature(role, key_id, issued_at)
    raw = f"{role}:{key_id}:{issued_at}:{signature}".encode()
    return base64.urlsafe_b64encode(raw).decode()


def _read_session_token(token: str) -> tuple[str, str] | None:
    try:
        raw = base64.urlsafe_b64decode(token.encode()).decode()
        role, key_id, issued_at_raw, signature = raw.rsplit(":", 3)
        issued_at = int(issued_at_raw)
    except Exception:  # noqa: BLE001
        return None
    if role not in _VALID_ROLES or time.time() - issued_at > SESSION_TTL_SECONDS:
        return None
    expected = _session_signature(role, key_id, issued_at)
    if not hmac.compare_digest(signature, expected):
        return None
    return role, key_id


def require_auth(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ri_session: str | None = Cookie(default=None, alias=SESSION_COOKIE),
) -> dict:
    """API-key or signed HttpOnly session cookie authentication (prototype RBAC)."""
    if x_api_key:
        resolved = _role_for_key(x_api_key)
        if resolved is None:
            raise HTTPException(status_code=401, detail="Invalid API key")
        role, key_id = resolved
        return {"role": role, "auth": "api_key", "key_id": key_id}
    if ri_session:
        claims = _read_session_token(ri_session)
        if claims is None:
            raise HTTPException(status_code=401, detail="Invalid or expired session")
        role, key_id = claims
        return {"role": role, "auth": "session", "key_id": key_id}
    raise HTTPException(status_code=401, detail="Missing X-API-Key header")


def require_admin(auth: Annotated[dict, Depends(require_auth)]) -> dict:
    if auth["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin role required")
    return auth
