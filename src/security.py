"""Authentication, password hashing, JWT issuance, and RBAC dependency guards."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Callable

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel


class Role(str, Enum):
    """Supported Role-Based Access Control roles."""

    ADMIN = "ADMIN"
    STAFF = "STAFF"
    CLIENT = "CLIENT"


class AuthenticatedUser(BaseModel):
    """Verified identity extracted from a JWT Bearer token."""

    id: int
    email: str
    full_name: str
    role: Role


_JWT_ALGORITHM = "HS256"
_JWT_EXPIRE_MINUTES = int(os.environ.get("JWT_EXPIRE_MINUTES", "480"))
_PBKDF2_ITERATIONS = 120_000
# Deterministic process-scoped fallback keeps local dev/test sessions valid across reloads
_DEFAULT_DEV_SECRET = os.environ.get(
    "JWT_SECRET",
    "dev-booking-concurrency-rbac-secret-key-change-in-prod-2026",
)

bearer_scheme = HTTPBearer(
    scheme_name="BearerAuth",
    description="JWT Bearer token obtained from POST /api/auth/login",
    auto_error=False,
)


def get_jwt_secret() -> str:
    """Return the active HS256 signing secret."""
    return os.environ.get("JWT_SECRET", _DEFAULT_DEV_SECRET)


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random salt."""
    salt = secrets.token_hex(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        _PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, iter_str, salt, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
    except (ValueError, TypeError):
        return False

    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    )
    return hmac.compare_digest(derived.hex(), expected_hex)


def create_access_token(
    *,
    user_id: int,
    email: str,
    full_name: str,
    role: Role | str,
    expires_minutes: int | None = None,
) -> str:
    """Create a signed HS256 JWT containing user identity and RBAC role claims."""
    now = datetime.now(timezone.utc)
    ttl = expires_minutes if expires_minutes is not None else _JWT_EXPIRE_MINUTES
    role_value = role.value if isinstance(role, Role) else str(role)
    payload = {
        "sub": str(user_id),
        "email": email,
        "full_name": full_name,
        "role": role_value,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=ttl)).timestamp()),
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=_JWT_ALGORITHM)


def decode_access_token(token: str) -> AuthenticatedUser:
    """Decode and validate an HS256 JWT token, raising 401 on any failure."""
    try:
        payload = jwt.decode(
            token,
            get_jwt_secret(),
            algorithms=[_JWT_ALGORITHM],
            options={"require": ["sub", "email", "role", "exp"]},
        )
        user_id = int(payload["sub"])
        role = Role(payload["role"])
        return AuthenticatedUser(
            id=user_id,
            email=str(payload["email"]),
            full_name=str(payload.get("full_name", "")),
            role=role,
        )
    except (jwt.PyJWTError, ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> AuthenticatedUser:
    """FastAPI dependency that requires and decodes a valid Bearer JWT."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decode_access_token(credentials.credentials)


def require_roles(*allowed_roles: Role | str) -> Callable[[AuthenticatedUser], AuthenticatedUser]:
    """FastAPI dependency factory enforcing RBAC role membership (returns 403)."""
    normalized = {r.value if isinstance(r, Role) else str(r) for r in allowed_roles}

    def _role_guard(
        current_user: AuthenticatedUser = Depends(get_current_user),
    ) -> AuthenticatedUser:
        if current_user.role.value not in normalized:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Role '{current_user.role.value}' is not authorized for this action. "
                    f"Required: {', '.join(sorted(normalized))}"
                ),
            )
        return current_user

    return _role_guard
