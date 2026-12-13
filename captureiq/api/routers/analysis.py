"""Analysis lifecycle router — start, cancel, status of analysis jobs."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request

from captureiq.api.schemas import (
    AnalysisJobResponse,
    AnalysisStatus,
    ErrorResponse,
)
from captureiq.core.config import AppConfig

if TYPE_CHECKING:
    from captureiq.core.database import AnalysisDB


router = APIRouter(prefix="/api/analysis", tags=["analysis"])


def _add_job(jobs_dict: Dict[str, dict], job_id: str, project_id: str) -> dict:
    """Create a new analysis job record."""
    job = {
        "id": job_id,
        "project_id": project_id,
        "status": AnalysisStatus.PENDING.value,
        "progress_percent": 0,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "result_session_id": None,
        "error_message": None,
    }
    jobs_dict[job_id] = job
    return job

def _get_job(jobs_dict: Dict[str, dict], job_id: str) -> Optional[dict]:
    """Retrieve a job record by id. Returns None if not found."""
    return jobs_dict.get(job_id)

def _update_job(jobs_dict: Dict[str, dict], job_id: str, **fields) -> Optional[dict]:
    """Update fields of an existing job and return the updated record."""
    job = jobs_dict.get(job_id)
    if job is None:
        return None
    for k, v in fields.items():
        job[k] = v
    job["updated_at"] = _now_iso()
    return job

def _list_jobs(jobs_dict: Dict[str, dict]) -> List[dict]:
    """Return all job records."""
    return list(jobs_dict.values())


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _config_from_request(config: Optional[Dict[str, Any]]) -> AppConfig:
    """Map the optional JSON config payload onto a validated AppConfig."""
    cfg = AppConfig()
    if not config:
        return cfg

    detector = str(config.get("detector", "")).upper()
    if detector in ("SIFT", "ORB"):
        cfg.detector_type = detector

    n_features = config.get("n_features")
    if isinstance(n_features, int) and 0 < n_features <= 20000:
        cfg.sift_params.n_features = n_features
        cfg.orb_params.n_features = n_features

    contrast = config.get("contrast_threshold")
    if isinstance(contrast, (int, float)) and 0.0 < float(contrast) < 1.0:
        cfg.sift_params.contrast_threshold = float(contrast)

    match_threshold = config.get("match_threshold")
    if isinstance(match_threshold, int) and match_threshold > 0:
        cfg.matching.min_inlier_count = match_threshold

    max_subset_size = config.get("max_subset_size")
    if isinstance(max_subset_size, int) and 1 <= max_subset_size <= 10000:
        cfg.selector.max_subset_size = max_subset_size

    epsilon_greedy = config.get("epsilon_greedy")
    if isinstance(epsilon_greedy, (int, float)) and 0.0 <= float(epsilon_greedy) <= 1.0:
        cfg.selector.epsilon_greedy = float(epsilon_greedy)

    candidate_strategy = str(config.get("candidate_strategy", "")).lower()
    if candidate_strategy in ("balanced", "exhaustive", "bounded", "gps"):
        cfg.candidate_strategy = candidate_strategy

    return cfg


def _run_analysis_job(
    app,
    job_id: str,
    project_id: str,
    directory: str,
    config_dict: Optional[Dict[str, Any]],
    resume_stage: Optional[str] = None,
) -> None:
    """Execute the analysis pipeline in a worker thread.

    A dedicated DB connection is opened inside the thread because SQLite
    connections are thread-affine.
    """
    from captureiq.core.database import AnalysisDB
    from captureiq.core.pipeline import AnalysisCancelled, AnalysisPipeline

    jobs = app.state.analysis_jobs
    db = AnalysisDB(app.state.db.db_path)

    def report(percent: float, message: str) -> None:
        job = jobs.get(job_id)
        if job is not None and job.get("status") != "cancelled":
            job["progress"] = round(percent, 1)
            job["message"] = message
            job["updated_at"] = _now_iso()

    def cancelled() -> bool:
        job = jobs.get(job_id)
        return bool(job is not None and job.get("status") == "cancelled")

    try:
        pipeline = AnalysisPipeline(
            db,
            config=_config_from_request(config_dict),
            progress=report,
            cancelled=cancelled,
            resume_stage=resume_stage,
        )
        outcome = pipeline.run(job_id, directory, project_id=project_id)

        job = jobs.get(job_id)
        if job is not None and job.get("status") != "cancelled":
            job["status"] = AnalysisStatus.COMPLETED.value
            job["progress"] = 100.0
            job["message"] = (
                f"Analysis complete: {outcome.image_count} images, "
                f"{outcome.valid_pairs} valid pairs, {outcome.selected_count} selected "
                f"({outcome.elapsed_seconds:.1f}s)"
            )
            job["finished_at"] = _now_iso()
            job["result_session_id"] = job_id
    except AnalysisCancelled:
        job = jobs.get(job_id)
        if job is not None:
            job["status"] = AnalysisStatus.CANCELLED.value
            job["message"] = "Cancelled by user."
            job["finished_at"] = _now_iso()
    except Exception as exc:  # noqa: BLE001 - surfaced to the job record
        job = jobs.get(job_id)
        if job is not None and job.get("status") != "cancelled":
            job["status"] = AnalysisStatus.FAILED.value
            job["message"] = f"Analysis failed: {exc}"
            job["error_message"] = str(exc)
            job["finished_at"] = _now_iso()
        try:
            db.update_session_status(project_id, "error")
        except Exception:
            pass
    finally:
        try:
            db.close()
        except Exception:
            pass


def _to_job_response(job: dict) -> AnalysisJobResponse:
    """Convert internal job record to a Pydantic response DTO."""
    return AnalysisJobResponse(
        id=job["id"],
        project_id=job["project_id"],
        status=AnalysisStatus(job["status"]),
        progress_percent=job.get("progress", 0.0),
        message=job.get("message"),
        started_at=job.get("started_at"),
        finished_at=job.get("finished_at"),
    )


@router.post(
    "/start",
    response_model=AnalysisJobResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def start_analysis(project_id: str = None, config: Optional[Dict[str, Any]] = None, request: Request = None):
    """Start a new analysis job for the given project.

    The FastAPI query parameter `project_id` must match an imported project in SQLite.
    Optional `config` allows override of detector, threshold, and subset selection params.
    """
    if not project_id:
        raise HTTPException(status_code=400, detail="project_id query parameter is required.")

    db = request.app.state.db
    session = db.get_project_session(project_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Project not found for analysis: {project_id}",
        )

    job_id = f"job_{uuid.uuid4().hex[:8]}"
    now = _now_iso()

    jobs_dict = request.app.state.analysis_jobs

    # Create the job record (in-memory until persistent store)
    job = {
        "id": job_id,
        "project_id": project_id,
        "status": AnalysisStatus.RUNNING.value,
        "progress": 0.0,
        "message": "Analysis initiated.",
        "started_at": now,
        "finished_at": None,
        "config": config or {},
        "_start_ts": time.time(),
    }
    jobs_dict[job_id] = job

    # Persist a session row keyed by the job_ ID so /api/results/{job_id} works.
    db.create_session(job_id, "", "analyzing", image_count=0, detector_type="")
    db.update_session_status(project_id, AnalysisStatus.ANALYZING.value, updated_at=now)

    directory = session.directory or session.project_dir or ""
    if not directory:
        jobs_dict[job_id]["status"] = AnalysisStatus.FAILED.value
        jobs_dict[job_id]["message"] = "Project directory is missing."
        raise HTTPException(status_code=400, detail="Project directory is missing.")

    worker = threading.Thread(
        target=_run_analysis_job,
        args=(request.app, job_id, project_id, directory, config),
        name=f"captureiq-analysis-{job_id}",
        daemon=True,
    )
    worker.start()

    return _to_job_response(job)


@router.post(
    "/cancel/{job_id}",
    response_model=AnalysisJobResponse,
    responses={404: {"model": ErrorResponse}},
)
def cancel_analysis(job_id: str, request: Request = None):
    """Cancel a running analysis job."""
    jobs_dict = request.app.state.analysis_jobs
    if job_id not in jobs_dict:
        raise HTTPException(
            status_code=404,
            detail=f"Analysis job not found: {job_id}",
        )

    now = _now_iso()
    jobs_dict[job_id]["status"] = AnalysisStatus.CANCELLED.value
    jobs_dict[job_id]["message"] = "Cancelled by user."
    jobs_dict[job_id]["finished_at"] = now

    db = request.app.state.db
    try:
        db.record_checkpoint(
            job_id,
            "cancelled",
            float(jobs_dict[job_id].get("progress", 0.0)),
            "Cancelled by user.",
        )
    except Exception:
        pass

    return _to_job_response(jobs_dict[job_id])


@router.post(
    "/resume/{job_id}",
    response_model=AnalysisJobResponse,
    responses={404: {"model": ErrorResponse}, 400: {"model": ErrorResponse}},
)
def resume_analysis(job_id: str, request: Request = None):
    """Resume a cancelled or failed analysis from the last persisted pipeline stage."""
    jobs = request.app.state.analysis_jobs
    old_job = jobs.get(job_id)
    if old_job is None:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    if old_job["status"] not in (AnalysisStatus.CANCELLED.value, AnalysisStatus.FAILED.value):
        raise HTTPException(status_code=400, detail="Only cancelled or failed jobs can be resumed.")

    db = request.app.state.db
    project_id = old_job["project_id"]
    project = db.get_project_session(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    checkpoint = db.get_checkpoint(job_id)
    resume_stage = checkpoint["stage"] if checkpoint else "scan"
    new_job_id = f"job_{uuid.uuid4().hex[:8]}"
    now = _now_iso()
    job = {
        "id": new_job_id,
        "project_id": project_id,
        "status": AnalysisStatus.RUNNING.value,
        "progress": checkpoint["progress"] if checkpoint else 0.0,
        "message": f"Resuming from {resume_stage}.",
        "started_at": now,
        "finished_at": None,
        "config": old_job.get("config", {}),
        "_start_ts": time.time(),
    }
    jobs[new_job_id] = job
    db.create_session(new_job_id, "", "analyzing", image_count=0, detector_type="")
    db.update_session_status(project_id, AnalysisStatus.ANALYZING.value, updated_at=now)

    worker = threading.Thread(
        target=_run_analysis_job,
        args=(request.app, new_job_id, project_id, project.directory or project.project_dir,
              old_job.get("config", {}), resume_stage),
        name=f"captureiq-resume-{new_job_id}",
        daemon=True,
    )
    worker.start()
    return _to_job_response(job)


@router.get(
    "/{job_id}/progress",
    response_model=dict,
)
def get_progress(job_id: str, request: Request = None):
    """Get detailed progress information for a job."""
    jobs_dict = request.app.state.analysis_jobs
    if job_id not in jobs_dict:
        raise HTTPException(
            status_code=404,
            detail=f"Analysis job not found: {job_id}",
        )

    job = jobs_dict[job_id]
    elapsed = time.time()
    return {
        "job_id": job_id,
        "status": job["status"],
        "progress_percent": job.get("progress", 0.0),
        "message": job.get("message"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "uptime_seconds": round(elapsed - jobs_dict[job_id].get("_start_ts", elapsed), 1),
    }


@router.get(
    "/list",
    response_model=list[AnalysisJobResponse],
)
def list_analysis(project_id: Optional[str] = None, request: Request = None):
    """List analysis jobs, optionally filtered by project."""
    jobs_dict = request.app.state.analysis_jobs
    jobs = list(jobs_dict.values())

    if project_id:
        jobs = [j for j in jobs if j["project_id"] == project_id]

    return [_to_job_response(j) for j in jobs]


@router.get(
    "/{job_id}",
    response_model=AnalysisJobResponse,
    responses={404: {"model": ErrorResponse}},
)
def get_analysis_status(job_id: str, request: Request = None):
    """Get status of an analysis job."""
    jobs_dict = request.app.state.analysis_jobs
    if job_id not in jobs_dict:
        raise HTTPException(
            status_code=404,
            detail=f"Analysis job not found: {job_id}",
        )

    return _to_job_response(jobs_dict[job_id])
