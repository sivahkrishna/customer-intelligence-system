"""Password hashing and JWT helpers. No web or database code lives here."""

from datetime import datetime, timedelta, timezone

import jwt
from pwdlib import PasswordHash

from backend.app.config import settings

ALGORITHM = "HS256"

_password_hash = PasswordHash.recommended()  # Argon2
# Used so a login for a non-existent user costs the same time as a real one
_DUMMY_HASH = _password_hash.hash("not-a-real-password")


def hash_password(password: str) -> str:
    return _password_hash.hash(password)


def verify_password(password: str, hashed_password: str | None) -> bool:
    """Check a password. With no stored hash, still do the work and return False."""
    if hashed_password is None:
        _password_hash.verify(password, _DUMMY_HASH)
        return False
    return _password_hash.verify(password, hashed_password)


def create_access_token(user_id: int) -> tuple[str, int]:
    """Return (token, seconds until it expires)."""
    expires_in = settings.access_token_expire_minutes * 60
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),  # JWT requires the subject to be a string
        "iat": now,
        "exp": now + timedelta(seconds=expires_in),
    }
    return jwt.encode(payload, settings.secret_key, algorithm=ALGORITHM), expires_in


def decode_access_token(token: str) -> int | None:
    """Return the user id in a valid token, or None if it is invalid or expired."""
    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
        return int(payload["sub"])
    except (jwt.InvalidTokenError, ValueError, KeyError):
        return None