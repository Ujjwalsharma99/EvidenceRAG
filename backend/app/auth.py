"""Server-side Supabase access-token verification and user identity dependency."""
from dataclasses import dataclass, field
from uuid import UUID

import httpx
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings, get_settings

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    """Identity returned by Supabase Auth after server-side token validation."""

    id: str
    # Kept only for forwarding the verified user session to RLS-protected APIs.
    # Excluding it from repr prevents accidental credential disclosure in logs.
    access_token: str = field(default="", repr=False, compare=False)


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing, invalid, or expired access token",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def verify_supabase_access_token(
    token: str,
    settings: Settings,
    *,
    client: httpx.AsyncClient | None = None,
) -> AuthenticatedUser:
    """Ask Supabase Auth to verify a user access token and return its user ID.

    Supabase's supported Get User endpoint validates the JWT on the Auth server,
    including its signature and time/issuer/audience claims. This works with both
    asymmetric signing keys and legacy HS256 projects without trusting browser
    claims or requiring the JWT signing secret in this application.
    """
    if not settings.supabase_url or not settings.supabase_publishable_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase authentication is not configured on the server",
        )

    url = f"{settings.supabase_url.rstrip('/')}/auth/v1/user"
    headers = {
        "apikey": settings.supabase_publishable_key,
        "Authorization": f"Bearer {token}",
    }

    try:
        if client is not None:
            response = await client.get(url, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=5.0, follow_redirects=False) as auth_client:
                response = await auth_client.get(url, headers=headers)
    except httpx.HTTPError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase authentication service is unavailable",
        ) from None

    if response.status_code in (401, 403):
        raise _unauthorized()
    if response.status_code != status.HTTP_200_OK:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase authentication service returned an unexpected response",
        )

    try:
        user_id = str(UUID(response.json()["id"]))
    except (KeyError, TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase authentication service returned an invalid user",
        ) from None
    return AuthenticatedUser(id=user_id, access_token=token)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> AuthenticatedUser:
    """Reusable dependency that returns the ID verified by Supabase Auth."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()
    return await verify_supabase_access_token(credentials.credentials, settings)


async def require_user_scoped_storage(
    _user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> AuthenticatedUser:
    """Keep document routes fail-closed until tenant isolation is verified and enabled."""
    if not settings.enable_tenant_rag:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Owner-scoped document access is not enabled",
        )
    return _user
