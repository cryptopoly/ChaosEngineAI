"""Phase 3.7: workspace knowledge stack routes.

CRUD over workspace metadata + per-workspace document listing.
Document upload / delete reuse the existing `state.upload_document`
path with a different target dir; ChatSession assignment is a
PATCH on the session.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, UploadFile, File
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend_service.i18n import localized_detail
from backend_service.helpers.workspaces import WorkspaceRegistry
# Uploads change the same file under this lock, so every change here takes it too (BC-18).
from backend_service.state.documents import _WORKSPACE_DOCS_LOCK

router = APIRouter(prefix="/api/workspaces", tags=["workspaces"])


def _get_registry(_request: Request) -> WorkspaceRegistry:
    """The list as it is on disk now: a kept copy missed the uploads and erased them at the next save."""
    from backend_service.app import WORKSPACES_PATH, WORKSPACES_DIR
    return WorkspaceRegistry(WORKSPACES_PATH, WORKSPACES_DIR)


class WorkspaceRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)


class WorkspaceUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    description: str | None = Field(default=None, max_length=2000)


@router.get("")
def list_workspaces(request: Request) -> dict[str, Any]:
    return {"workspaces": _get_registry(request).list_all()}


@router.post("")
def create_workspace(request: Request, body: WorkspaceRequest) -> dict[str, Any]:
    with _WORKSPACE_DOCS_LOCK:
        return {"workspace": _get_registry(request).create(body.title, body.description)}


@router.patch("/{workspace_id}")
def update_workspace(
    request: Request,
    workspace_id: str,
    body: WorkspaceUpdateRequest,
) -> dict[str, Any]:
    with _WORKSPACE_DOCS_LOCK:
        updated = _get_registry(request).update(workspace_id, title=body.title, description=body.description)
    if updated is None:
        raise HTTPException(
            status_code=404,
            detail=localized_detail(request, "Workspace not found"),
        )
    return {"workspace": updated}


@router.delete("/{workspace_id}")
def delete_workspace(request: Request, workspace_id: str) -> dict[str, Any]:
    with _WORKSPACE_DOCS_LOCK:
        deleted = _get_registry(request).delete(workspace_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=localized_detail(request, "Workspace not found"),
        )
    return {"deleted": True, "id": workspace_id}


@router.post("/{workspace_id}/documents")
async def upload_workspace_document(
    request: Request,
    workspace_id: str,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    if _get_registry(request).get(workspace_id) is None:
        raise HTTPException(
            status_code=404,
            detail=localized_detail(request, "Workspace not found"),
        )
    state = request.app.state.chaosengine
    raw = await file.read()
    # In a worker thread: text extraction and chunking would otherwise hold up the event loop.
    document = await run_in_threadpool(
        state.upload_workspace_document,
        workspace_id=workspace_id,
        filename=file.filename or "document",
        data=raw,
    )
    return {"document": document}


@router.delete("/{workspace_id}/documents/{doc_id}")
def delete_workspace_document(
    request: Request,
    workspace_id: str,
    doc_id: str,
) -> dict[str, Any]:
    if _get_registry(request).get(workspace_id) is None:
        raise HTTPException(
            status_code=404,
            detail=localized_detail(request, "Workspace not found"),
        )
    state = request.app.state.chaosengine
    return state.delete_workspace_document(workspace_id, doc_id)
