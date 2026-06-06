"""JWT authentication utilities for the FastAPI application."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel

from api.config import get_api_config

_bearer = HTTPBearer(auto_error=True)


class TokenPayload(BaseModel):
    sub: str
    exp: datetime | None = None


def create_access_token(
    subject: str,
    secret: str,
    algorithm: str = "HS256",
    expire_minutes: int = 60,
) -> str:
    """Create a signed JWT token."""
    expire = datetime.now(timezone.utc) + timedelta(minutes=expire_minutes)
    payload: dict[str, Any] = {"sub": subject, "exp": expire}
    return jwt.encode(payload, secret, algorithm=algorithm)


def decode_token(token: str, secret: str, algorithm: str = "HS256") -> TokenPayload:
    """Decode and validate a JWT token. Raises HTTPException on failure."""
    try:
        data = jwt.decode(token, secret, algorithms=[algorithm])
        return TokenPayload(**data)
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
) -> TokenPayload:
    """FastAPI dependency — validates Bearer JWT and returns the token payload."""
    cfg = get_api_config()
    return decode_token(
        credentials.credentials,
        secret=cfg.jwt_secret,
        algorithm=cfg.jwt_algorithm,
    )
