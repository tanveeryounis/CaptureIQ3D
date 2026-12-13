"""Pydantic schemas for CaptureIQ3D API request/response validation."""

from __future__ import annotations

import os
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AnalysisStatus(str, Enum):
    PENDING = "pending"
    ANALYZING = "analyzing"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProjectStatus(str, Enum):
    IMPORTED = "imported"
    SCANNING = "scanning"
    SCAN_COMPLETED = "scan_completed"
    ANALYZING = "analyzing"
    COMPLETE = "complete"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class ProjectImportRequest(BaseModel):
    directory: str = Field(..., description="Absolute or relative path to the project image directory.")

    @field_validator("directory")
    @classmethod
    def validate_directory(cls, v: str) -> str:
        """Reject empty, traversal and unresolvable paths early."""
        stripped = v.strip()
        if not stripped:
            raise ValueError("directory must not be empty or whitespace.")
        # Reject path-traversal attempts
        normalised = os.path.normpath(stripped).replace("\\", "/")
        if ".." in normalised.split("/"):
            raise ValueError("directory contains path-traversal sequences (..) which are rejected for security.")
        return stripped


class AnalysisStartRequest(BaseModel):
    project_id: str = Field(..., description="Unique project identifier returned on import.")
    config: Optional[Dict[str, Any]] = Field(default=None, description="Optional override configuration.")


class CancelAnalysisRequest(BaseModel):
    analysis_id: str = Field(..., description="The analysis job ID to cancel.")


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------


class ProjectResponse(BaseModel):
    id: str
    directory: str
    status: ProjectStatus
    created_at: str
    updated_at: str
    image_count: int = 0
    quality_scores_path: Optional[str] = None
    connectivity_path: Optional[str] = None
    selection_path: Optional[str] = None
    export_paths: List[str] = []
    model_config = ConfigDict(from_attributes=True)


class AnalysisJobResponse(BaseModel):
    id: str
    project_id: str
    status: AnalysisStatus
    progress_percent: float = 0.0
    message: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    model_config = ConfigDict(from_attributes=True)

    job_id: str = Field(alias="id", serialization_alias="job_id")


class ResultsResponse(BaseModel):
    session_id: Optional[str] = None
    quality_scores: Optional[List[Dict[str, Any]]] = None
    connectivity_graph_path: Optional[str] = None
    selected_subset: Optional[List[str]] = None
    readiness_score: Optional[float] = None
    export_paths: List[str] = []
    graph_stats: Optional[Dict[str, Any]] = None
    components: List[List[str]] = []
    edge_details: List[Dict[str, Any]] = []
    articulation_points: List[str] = []


class SelectionResponse(BaseModel):
    selected_images: List[str]
    removed_images: List[str]
    method: str
    selection_criteria: Dict[str, Any]
    metrics: Dict[str, float]
    model_config = ConfigDict(from_attributes=True)


class ExportPathsResponse(BaseModel):
    paths: List[str]
    base_directory: Optional[str] = None
    model_config = ConfigDict(from_attributes=True)


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None


class StatusResponse(BaseModel):
    status: str
    version: str
    project_count: int
    analysis_count: int
