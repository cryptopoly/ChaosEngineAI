from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from backend_service.helpers.gpu import gpu_status_snapshot
from backend_service.helpers.network import same_token
from backend_service.helpers.system import _runtime_label
from backend_service.state.page_answer import known_to_page

router = APIRouter()


def _may_see_details(request: Request) -> bool:
    """The route needs no key, so a stranger on the network hears only that the backend runs. The key, or being a
    program on this computer (which may read the key anyway), opens the folder, the loaded model and the engines."""
    from backend_service.app import _extract_auth_token
    from backend_service.routes.auth import session_refusal

    app = request.app
    if not getattr(app.state, "chaosengine_require_api_auth", True) or session_refusal(request) is None:
        return True
    return same_token(_extract_auth_token(request), str(app.state.chaosengine_api_token))


@router.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    from backend_service.app import WORKSPACE_ROOT, app_version

    if not _may_see_details(request):
        return {"status": "ok", "appVersion": app_version}
    state = request.app.state.chaosengine
    capabilities = state.runtime.capabilities
    loaded_model = state.runtime.loaded_model
    return {
        "status": "ok",
        "workspaceRoot": str(WORKSPACE_ROOT),
        "runtime": _runtime_label(capabilities.to_dict()),
        "appVersion": app_version,
        "engine": state.runtime.engine.engine_name,
        "loadedModel": loaded_model.to_dict() if loaded_model is not None else None,
        "nativeBackends": capabilities.to_dict(),
    }


@router.get("/api/jobs/finished")
def jobs_finished() -> dict[str, int]:
    """How many heavy jobs (image, video, music, speech) have run and ended since the backend started, whoever
    started them. An open gallery or library polls this small figure and reads its list again when it moves."""
    from backend_service.helpers.job_queue import HEAVY_JOBS

    return {"finished": HEAVY_JOBS.finished}


@router.get("/api/workspace")
def workspace(request: Request) -> dict[str, Any]:
    state = request.app.state.chaosengine
    known = known_to_page(request.headers.get("accept"))
    return state.workspace() if known is None else state.page_workspace(known)


@router.get("/api/runtime")
def runtime_status(request: Request) -> dict[str, Any]:
    state = request.app.state.chaosengine
    return state.runtime.status(
        active_requests=state.active_requests,
        requests_served=state.requests_served,
    )


@router.get("/api/system/gpu-status")
def system_gpu_status() -> dict[str, Any]:
    """Unified GPU availability summary for the frontend warning banner.

    Returns whether torch sees CUDA / MPS on the current host, whether an
    NVIDIA driver is visible on ``PATH``, and a human-readable recommendation
    string when torch fell back to CPU on a box that clearly has an NVIDIA
    GPU. Safe to call before any model is loaded.
    """
    return gpu_status_snapshot()
