"""Project lifecycle router — import, reimport, status."""

from __future__ import annotations

import os
import secrets
import shutil
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

from captureiq.api.schemas import (
    AnalysisStatus,
    ErrorResponse,
    ProjectImportRequest,
    ProjectResponse,
    ProjectStatus,
)
from captureiq.core.database import AnalysisDB, SessionManager

router = APIRouter(prefix="/api/projects", tags=["projects"])


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_job_session(session: "Session") -> bool:
    """Analysis jobs persist a helper session row; they are not projects."""
    return (session.id or "").startswith("job_") or not (session.directory or "").strip()


def _to_response(session: "Session") -> ProjectResponse:
    """Convert a database session record to a ProjectResponse DTO."""
    from captureiq.core.database import Session as _Session

    s = session  # alias for clarity
    try:
        status_value = ProjectStatus(s.status) if isinstance(s.status, str) else s.status
    except ValueError:
        # Legacy/unknown rows (e.g. pre-1.0 databases) fall back to "imported"
        # rather than crashing the whole project listing.
        status_value = ProjectStatus.IMPORTED
    return ProjectResponse(
        id=s.id,
        directory=s.directory,
        status=status_value,
        created_at=s.created_at or _now_iso(),
        updated_at=s.updated_at or _now_iso(),
        image_count=s.image_count or 0,
        quality_scores_path=s.quality_scores_path,
        connectivity_path=s.connectivity_path,
        selection_path=s.selection_path,
        export_paths=s.export_paths if isinstance(s.export_paths, list) else [],
    )


@router.post("", response_model=ProjectResponse, responses={400: {"model": ErrorResponse}})
def import_project(req: ProjectImportRequest, request: Request):
    """Import an image project directory for analysis.

    Validates the path (rejects traversal), records it in SQLite, and returns
    a stable project ID that downstream endpoints use.
    """
    db = request.app.state.db
    existing = db.get_project(req.directory)
    if existing is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Project already exists for directory: {req.directory}",
        )

    dir_path = os.path.abspath(req.directory)

    # Re-check absolute path still resolves (race guard)
    if not os.path.isdir(dir_path):
        raise HTTPException(
            status_code=400,
            detail=f"Directory does not exist: {dir_path}",
        )

    project_id = f"proj_{secrets.token_hex(8)}"
    now = _now_iso()

    # Count images
    image_count = 0
    supported_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    try:
        for root, _dirs, files in os.walk(dir_path):
            image_count += sum(1 for f in files if os.path.splitext(f)[1].lower() in supported_exts)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Cannot walk directory: {exc}")

    session_id = db.create_session(
        project_id=project_id,
        directory=dir_path,
        status=ProjectStatus.IMPORTED.value,
        image_count=image_count,
        created_at=now,
        updated_at=now,
    )

    return _to_response(db.get_session(session_id))


@router.post("/reimport/{project_id}", response_model=ProjectResponse, responses={404: {"model": ErrorResponse}})
def reimport_project(project_id: str, request: Request):
    """Re-open (re-import) an existing project. Useful when images have been added/removed."""
    db = request.app.state.db
    session = db.get_project_session(project_id)

    if session is None or _is_job_session(session):
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

    dir_path = os.path.abspath(session.directory)

    if not os.path.isdir(dir_path):
        raise HTTPException(
            status_code=400,
            detail=f"Directory no longer accessible: {dir_path}",
        )

    # Re-count images
    supported_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    image_count = 0
    try:
        for root, _dirs, files in os.walk(dir_path):
            image_count += sum(1 for f in files if os.path.splitext(f)[1].lower() in supported_exts)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Cannot walk directory: {exc}")

    now = _now_iso()
    db.update_session_status(project_id, ProjectStatus.SCAN_COMPLETED.value, updated_at=now)
    db.set_image_count(project_id, image_count)

    return _to_response(db.get_project_session(project_id))


@router.get("", response_model=list[ProjectResponse])
def list_projects(request: Request):
    """List all imported projects."""
    db = request.app.state.db
    sessions = [s for s in db.list_sessions() if not _is_job_session(s)]
    return [_to_response(s) for s in sessions]


@router.get("/{project_id}", response_model=ProjectResponse, responses={404: {"model": ErrorResponse}})
def get_project(project_id: str, request: Request):
    """Get project details by ID."""
    db = request.app.state.db
    session = db.get_project_session(project_id)

    if session is None or _is_job_session(session):
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

    return _to_response(session)


@router.delete("/{project_id}", status_code=204)
def delete_project(project_id: str, request: Request):
    """Delete a project and its session records from the database."""
    db = request.app.state.db
    session = db.get_project_session(project_id)

    if session is None or _is_job_session(session):
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

    db.delete_session(project_id)


@router.get("/{project_id}/status", response_model=dict)
def get_project_status(project_id: str, request: Request):
    """Get a lightweight status check for a project."""
    db = request.app.state.db
    session = db.get_project_session(project_id)

    if session is None or _is_job_session(session):
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

    return {
        "project_id": session.id,
        "directory": session.directory,
        "status": session.status,
        "image_count": session.image_count or 0,
        "created_at": session.created_at,
        "updated_at": session.updated_at,
    }
