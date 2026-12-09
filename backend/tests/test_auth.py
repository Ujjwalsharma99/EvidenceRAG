"""Supabase token verification tests; no real project or credentials required."""
import asyncio
from uuid import UUID

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from fastapi import Depends, FastAPI

from app.auth import AuthenticatedUser, get_current_user, verify_supabase_access_token
from app.config import Settings

USER_ID = "123e4567-e89b-12d3-a456-426614174000"
SETTINGS = Settings(
    supabase_url="https://example-project.supabase.co",
    supabase_publishable_key="sb_publishable_test-placeholder",
)


def test_successful_verification_uses_supabase_auth_and_returns_verified_user():
    seen = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers.get("authorization")
        seen["apikey"] = request.headers.get("apikey")
        return httpx.Response(200, json={"id": USER_ID, "email": "reader@example.test"})

    async def verify():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            return await verify_supabase_access_token("opaque-test-access-token", SETTINGS, client=client)

    user = asyncio.run(verify())
    assert user == AuthenticatedUser(id=USER_ID)
    assert UUID(user.id)
    assert seen == {
        "url": "https://example-project.supabase.co/auth/v1/user",
        "authorization": "Bearer opaque-test-access-token",
        "apikey": "sb_publishable_test-placeholder",
    }


@pytest.mark.parametrize("token", ["invalid-test-token", "expired-test-token"])
def test_invalid_or_expired_token_rejected_by_supabase(token):
    def handle(_request: httpx.Request) -> httpx.Response:
        message = "Token expired" if token.startswith("expired") else "Invalid JWT"
        return httpx.Response(401, json={"message": message})

    async def verify():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            await verify_supabase_access_token(token, SETTINGS, client=client)

    with pytest.raises(HTTPException) as exc:
        asyncio.run(verify())
    assert exc.value.status_code == 401
    assert exc.value.headers["WWW-Authenticate"] == "Bearer"
    assert "Invalid JWT" not in str(exc.value.detail)


def test_supabase_configuration_missing_fails_closed():
    async def verify():
        await verify_supabase_access_token("opaque-test-token", Settings())

    with pytest.raises(HTTPException) as exc:
        asyncio.run(verify())
    assert exc.value.status_code == 503


def test_missing_bearer_token_returns_401_and_never_uses_browser_user_id():
    app = FastAPI()

    @app.get("/protected")
    async def protected(user: AuthenticatedUser = Depends(get_current_user)):
        return {"user_id": user.id}

    with TestClient(app) as client:
        response = client.get("/protected", headers={"X-User-Id": USER_ID})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
