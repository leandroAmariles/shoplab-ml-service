"""Administration credential of POST /admin/reload (FR-017)."""

import hmac
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.domain.errors import ReloadDisabledError, UnauthorizedError

_bearer = HTTPBearer(auto_error=False, description="ML_SERVICE_ADMIN_TOKEN")


def require_admin(
    request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]
) -> None:
    token = request.app.state.settings.admin_token
    if token is None:
        raise ReloadDisabledError()
    # Constant time, over bytes: compare_digest rejects non-ASCII strings.
    expected = token.get_secret_value().encode()
    if credentials is None or not hmac.compare_digest(credentials.credentials.encode(), expected):
        raise UnauthorizedError()
