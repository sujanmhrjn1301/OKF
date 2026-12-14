"""
web_session.py -- Stateless HMAC-SHA256 signed session tokens for the web API.

Token format: "<user_id>.<expires_unix>.<hex_signature>"
The signing secret is read from the APP_SECRET_KEY environment variable only.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import time

SESSION_TTL_SECONDS = 60 * 60 * 12
_MIN_SECRET_LENGTH = 32


class InvalidSessionToken(Exception):
    """Raised when a session token is malformed, tampered with, or expired."""


def _secret() -> bytes:
    secret = os.getenv("APP_SECRET_KEY", "")
    if len(secret) < _MIN_SECRET_LENGTH:
        raise RuntimeError(f"APP_SECRET_KEY must be set and at least {_MIN_SECRET_LENGTH} characters long.")
    return secret.encode("utf-8")


def validate_configuration() -> None:
    """Fail fast at startup if the signing secret is missing or weak."""
    _secret()


def _sign(payload: str) -> str:
    return hmac.new(_secret(), payload.encode("utf-8"), hashlib.sha256).hexdigest()


def issue_token(user_id: str, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
    payload = f"{user_id}.{int(time.time()) + ttl_seconds}"
    return f"{payload}.{_sign(payload)}"


def verify_token(token: str) -> str:
    """Return the user_id embedded in a valid token, otherwise raise InvalidSessionToken."""
    try:
        user_id, expires_str, signature = token.split(".")
        expires_at = int(expires_str)
    except ValueError as exc:
        raise InvalidSessionToken("Malformed session token.") from exc

    if not hmac.compare_digest(_sign(f"{user_id}.{expires_str}"), signature):
        raise InvalidSessionToken("Invalid session token signature.")
    if expires_at < time.time():
        raise InvalidSessionToken("Session token expired.")
    return user_id
