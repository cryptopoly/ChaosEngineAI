from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend_service.app import _is_loopback_host
from backend_service.helpers.network import came_through_proxy
from backend_service.i18n import localized_detail

router = APIRouter()


def session_refusal(request: Request) -> str | None:
    """Why this caller may not read the API key without having it, or ``None`` for a program on this computer."""
    client_host = request.client.host if request.client else None
    # A web server on this computer passes its visitors' requests on from a loopback address.
    if not _is_loopback_host(client_host) or came_through_proxy(request):
        return "Session bootstrap is only available from localhost."
    # A page whose own name was pointed at 127.0.0.1 (DNS rebinding) calls this same-origin, so the browser
    # sends no Origin: the name it used is still in Host, and the app only ever asks by a loopback name.
    if not _is_loopback_host(request.url.hostname):
        return "Session bootstrap is only available from localhost."
    origin = request.headers.get("origin", "").strip()
    if origin and origin not in set(getattr(request.app.state, "chaosengine_allowed_origins", ())):
        return "Origin is not allowed to bootstrap an API session."
    return None


@router.get("/api/auth/session")
def auth_session(request: Request) -> dict[str, Any]:
    refusal = session_refusal(request)
    if refusal:
        raise HTTPException(status_code=403, detail=localized_detail(request, refusal))

    state = request.app.state.chaosengine
    return {
        "apiToken": request.app.state.chaosengine_api_token,
        "apiBase": f"http://127.0.0.1:{state.server_port}",
        "tokenType": "Bearer",
    }
