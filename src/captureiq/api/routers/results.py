"""Results and selection router — query, subset selection, export paths."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from fastapi import APIRouter, Body, HTTPException, Path, Query, Request

from captureiq.api.schemas import (
    ErrorResponse,
    ExportPathsResponse,
    ResultsResponse,
    SelectionResponse,
)

if TYPE_CHECKING:
    from captureiq.core.database import AnalysisDB


router = APIRouter(prefix="/api/results", tags=["results"])


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ------------------------------------------------------------------ #
# GET /api/results/{session_id}                                      #
# ------------------------------------------------------------------ #


@router.get(
    "/{session_id}",
    response_model=ResultsResponse,
    responses={404: {"model": ErrorResponse}},
)
def get_results(session_id: str, request: Request):
    """Return analysis results for a given session (or empty defaults)."""
    db = request.app.state.db
    session = db.get_session(session_id)

    project = db.get_project_session(session_id)
    if project is not None and (session is None or session.id.startswith("proj_")):
            candidates = [
                row for row in db.list_sessions()
                if row.id.startswith("job_")
                and row.directory == project.directory
                and row.status in ("complete", "completed")
            ]
            if candidates:
                candidates.sort(key=lambda row: row.updated_at or row.created_at, reverse=True)
                session = candidates[0]
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    resolved_session_id = session.id

    # Gather available data from the database.
    images = db.get_session_images(resolved_session_id)
    pairs = db.get_session_pairs(resolved_session_id)
    selected_filenames = db.get_session_selection(resolved_session_id)

    # Build quality_scores list from image records (each record is a tuple
    # matching SELECT * FROM images).  We return dicts keyed by column name.
    quality_scores: Optional[List[Dict[str, Any]]] = None
    if images:
        col_names = [desc[0] for desc in db.connect().execute("SELECT * FROM images LIMIT 0").description] or (
            "id", "session_id", "filename", "full_path", "width", "height",
            "format", "file_size", "exif_gps_lat", "exif_gps_lon",
            "focal_length_mm", "orientation_deg", "feature_count",
            "descriptor_file", "scanned_at"
        )
        quality_scores = [
            dict(zip(col_names, img)) for img in images
        ]
    else:
        quality_scores = []

    # Connectivity readiness proxy: fraction of attempted pairs that passed
    # geometric verification.  This is a heuristic, not a reconstruction guarantee.
    readiness_score: Optional[float] = None
    if pairs:
        valid = sum(1 for p in pairs if (p[6] if len(p) > 6 else 0))
        readiness_score = round(valid / max(len(pairs), 1), 4)

    valid_edges = [p for p in pairs if len(p) > 6 and p[6]]
    import networkx as nx
    graph = nx.Graph()
    graph.add_nodes_from(
        img[2] for img in images
        if len(img) > 2
    )
    graph.add_edges_from(
        (p[2], p[3], {"weight": p[5], "inlier_ratio": p[7]})
        for p in valid_edges
        if len(p) > 7
    )
    components = list(nx.connected_components(graph)) if graph.number_of_nodes() else []
    graph_stats = {
        "n_images": graph.number_of_nodes(),
        "n_edges": graph.number_of_edges(),
        "n_components": len(components),
        "largest_component_size": max((len(c) for c in components), default=0),
    }
    edge_details = [
        {
            "node_a": p[2],
            "node_b": p[3],
            "weight": p[5],
            "inlier_ratio": p[7],
        }
        for p in valid_edges
        if len(p) > 7
    ]
    articulation_points = []
    if graph.number_of_nodes():
        articulation_points = sorted(
            graph.nodes[n] if False else n
            for n in nx.articulation_points(graph)
        ) if len(components) == 1 else []

    # Determine export paths from session's project directory.
    base_dir = os.path.dirname(db.db_path) if db.db_path else ""
    project_dir = session.project_dir if session.project_dir else ""
    export_paths: List[str] = []
    if project_dir:
        for subdir in ["data", "data/features", "data/results", "exports"]:
            candidate = os.path.join(project_dir, subdir)
            if os.path.isdir(candidate):
                export_paths.append(candidate)

    return {
        "session_id": resolved_session_id,
        "quality_scores": quality_scores or [],
        "connectivity_graph_path": session.project_dir or None,
        "selected_subset": list(selected_filenames) if selected_filenames else [],
        "readiness_score": readiness_score,
        "export_paths": export_paths,
        "graph_stats": graph_stats,
        "components": [sorted(list(c)) for c in components],
        "edge_details": edge_details,
        "articulation_points": [
            str(n) for n in articulation_points
        ],
    }


@router.get(
    "/{session_id}/session-export",
    responses={404: {"model": ErrorResponse}},
)
def export_session_state(session_id: str, request: Request):
    """Export a portable JSON snapshot of one persisted analysis session."""
    db = request.app.state.db
    session = db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    return {
        "format": "captureiq3d-session",
        "version": 1,
        "session": {
            "name": session.name,
            "directory": session.directory,
            "status": session.status,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "image_count": session.image_count,
            "detector_type": session.detector_type,
            "pair_count": session.pair_count,
        },
        "images": [dict(zip(
            ("id", "session_id", "filename", "full_path", "width", "height", "format",
             "file_size", "exif_gps_lat", "exif_gps_lon", "focal_length_mm",
             "orientation_deg", "feature_count", "descriptor_file", "scanned_at"),
            row,
        )) for row in db.get_session_images(session_id)],
        "pairs": [dict(zip(
            ("id", "session_id", "image_a", "image_b", "match_count", "inlier_count",
             "valid_edge", "similarity_score", "computed_at"),
            row,
        )) for row in db.get_session_pairs(session_id)],
        "selection": db.get_session_selection(session_id),
    }


@router.post(
    "/session-import",
    responses={400: {"model": ErrorResponse}},
)
def import_session_state(body: Dict[str, Any] = Body(...), request: Request = None):
    """Import a previously exported CaptureIQ3D session snapshot."""
    if not isinstance(body, dict) or body.get("format") != "captureiq3d-session":
        raise HTTPException(status_code=400, detail="Unsupported session snapshot format.")

    snapshot = body.get("session")
    if not isinstance(snapshot, dict):
        raise HTTPException(status_code=400, detail="Session snapshot is missing session metadata.")

    import secrets
    db = request.app.state.db
    session_id = f"job_import_{secrets.token_hex(8)}"
    db.create_session(
        session_id,
        directory=str(snapshot.get("directory", "")),
        status="completed",
        image_count=int(snapshot.get("image_count", 0) or 0),
        detector_type=str(snapshot.get("detector_type", "SIFT")),
    )

    images = body.get("images", [])
    if isinstance(images, list):
        image_rows = []
        for row in images:
            if not isinstance(row, dict):
                continue
            image_rows.append((
                session_id,
                str(row.get("filename", "")),
                str(row.get("full_path", "")),
                row.get("width"),
                row.get("height"),
                row.get("format"),
                row.get("file_size"),
                row.get("exif_gps_lat"),
                row.get("exif_gps_lon"),
                row.get("focal_length_mm"),
                row.get("orientation_deg"),
                row.get("feature_count", 0),
                row.get("descriptor_file"),
                row.get("scanned_at"),
            ))
        if image_rows:
            db.insert_images(image_rows)

    pairs = body.get("pairs", [])
    if isinstance(pairs, list):
        pair_rows = []
        for row in pairs:
            if not isinstance(row, dict):
                continue
            pair_rows.append((
                session_id,
                str(row.get("image_a", "")),
                str(row.get("image_b", "")),
                row.get("match_count", 0),
                row.get("inlier_count", 0),
                row.get("valid_edge", 0),
                row.get("similarity_score", 0.0),
                row.get("computed_at"),
            ))
        if pair_rows:
            db.insert_pairs(pair_rows)

    selection = body.get("selection", [])
    if isinstance(selection, list):
        for filename in selection:
            db.insert_selection(session_id, str(filename), "imported_session", 0.0)

    return {"session_id": session_id, "imported": True}


# ------------------------------------------------------------------ #
# POST /api/results/selection                                        #
# ------------------------------------------------------------------ #


@router.post(
    "/selection",
    response_model=SelectionResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def create_selection(session_id: str = Query(...), body: Optional[Dict[str, Any]] = Body(default=None), request: Request = None):
    """Record a selected image subset for a session."""
    db = request.app.state.db
    session = db.get_session(session_id)

    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    # Extract selection parameters from body (or use sensible defaults).
    filenames: List[str] = (body or {}).get("filenames", [])
    method: str = (body or {}).get("method", "greedy_coverage")
    criteria: Dict[str, Any] = (body or {}).get("criteria", {})

    # Record each selected filename in the database.
    for fn in filenames:
        coverage = criteria.get("coverage_contribution", 0.0)
        db.insert_selection(session_id, fn, method, coverage)

    # Build response with full image list vs selected.
    all_images = db.get_session_images(session_id)
    col_names = ("id", "session_id", "filename", "full_path", "width", "height",
                 "format", "file_size", "exif_gps_lat", "exif_gps_lon",
                 "focal_length_mm", "orientation_deg", "feature_count",
                 "descriptor_file", "scanned_at")
    all_fns = [img[col_names.index("filename")] if col_names else img[2] for img in all_images] if all_images else []

    return {
        "selected_images": filenames,
        "removed_images": [f for f in all_fns if f not in filenames],
        "method": method,
        "selection_criteria": criteria,
        "metrics": {"total_images": len(all_fns), "selected_count": len(filenames)},
    }


# ------------------------------------------------------------------ #
# GET /api/results/export/paths/{session_id}                         #
# ------------------------------------------------------------------ #


@router.get(
    "/export/paths/{session_id}",
    response_model=ExportPathsResponse,
    responses={404: {"model": ErrorResponse}},
)
def get_export_paths(session_id: str, request: Request):
    """Return export paths associated with a session."""
    db = request.app.state.db
    session = db.get_session(session_id)

    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    base_dir = os.path.dirname(db.db_path) if db.db_path else ""
    project_dir = session.project_dir if session.project_dir else ""

    paths: List[str] = []
    candidates = ["data", "data/features", "data/results", "exports", "exports/3d"]
    for subdir in candidates:
        candidate = os.path.join(project_dir, subdir)
        # Also check base dir if project_dir is empty.
        alt_candidate = os.path.join(base_dir, subdir) if base_dir else None

        if os.path.isdir(candidate):
            paths.append(candidate)
        elif alt_candidate and os.path.isdir(alt_candidate):
            paths.append(alt_candidate)

    return {
        "paths": paths,
        "base_directory": project_dir or base_dir or None,
    }


@router.get(
    "/{session_id}/thumbnail/{filename}",
    responses={404: {"model": ErrorResponse}},
)
def get_result_thumbnail(session_id: str, filename: str, request: Request):
    """Serve an analysis image thumbnail only when it belongs to the resolved session."""
    db = request.app.state.db
    session = db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    image_rows = db.get_session_images(session_id)
    col_names = (
        "id", "session_id", "filename", "full_path", "width", "height",
        "format", "file_size", "exif_gps_lat", "exif_gps_lon",
        "focal_length_mm", "orientation_deg", "feature_count",
        "descriptor_file", "scanned_at",
    )
    requested = os.path.basename(filename)
    full_path = None
    for row in image_rows:
        data = dict(zip(col_names, row))
        if os.path.basename(str(data.get("filename", ""))) == requested:
            full_path = data.get("full_path") or os.path.join(session.directory, str(data.get("filename", "")))
            break
    if not full_path or not os.path.isfile(full_path):
        raise HTTPException(status_code=404, detail="Thumbnail source not found.")

    project_dir = os.path.abspath(session.directory or session.project_dir)
    candidate = os.path.abspath(full_path)
    try:
        if os.path.commonpath([project_dir, candidate]) != project_dir:
            raise HTTPException(status_code=403, detail="Thumbnail is outside the project directory.")
    except ValueError:
        raise HTTPException(status_code=403, detail="Thumbnail path is not accessible.")

    from fastapi.responses import FileResponse
    return FileResponse(candidate)


@router.post(
    "/{session_id}/export-dataset",
    responses={404: {"model": ErrorResponse}},
)
def export_selected_dataset(
    session_id: str,
    body: Dict[str, Any] = Body(default_factory=dict),
    request: Request = None,
):
    """Copy the persisted selected subset to an output directory with a hash manifest."""
    db = request.app.state.db
    session = db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    output_dir = str((body or {}).get("output_dir", "")).strip()
    if not output_dir:
        raise HTTPException(status_code=400, detail="output_dir is required.")

    selected = db.get_session_selection(session_id)
    if not selected:
        raise HTTPException(status_code=404, detail="No selected images found for this session.")

    project_dir = session.project_dir or session.directory
    mappings: list[tuple[str, str]] = []
    for index, filename in enumerate(selected):
        candidate = os.path.abspath(os.path.join(project_dir, filename))
        try:
            candidate_relative = os.path.commonpath([os.path.abspath(project_dir), candidate])
        except ValueError:
            candidate_relative = ""
        if candidate_relative != os.path.abspath(project_dir) or not os.path.isfile(candidate):
            raise HTTPException(status_code=400, detail=f"Selected image is outside project or missing: {filename}")
        mappings.append((candidate, os.path.basename(candidate)))

    from captureiq.dataset.export_manager import safe_export_files

    try:
        result = safe_export_files(output_dir, mappings, allow_overwrite=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Dataset export failed: {exc}") from exc

    return {
        "output_dir": os.path.abspath(output_dir),
        "exported_count": result.total_exported,
        "failed": result.failed_files,
        "skipped": result.skipped_files,
        "manifest_path": result.manifest_path,
    }


# ------------------------------------------------------------------ #
# GET /api/results/{session_id}/export/{format}                      #
# ------------------------------------------------------------------ #


@router.get(
    "/{session_id}/export/{fmt}",
    responses={404: {"model": ErrorResponse}},
)
def export_results(session_id: str = Path(..., pattern="^[A-Za-z0-9_-]+$"), fmt: str = Path(...), request: Request = None):
    """Export analysis results in the requested format (csv | json | html | pdf)."""
    fmt = fmt.lower()
    if fmt not in ("csv", "json", "html", "pdf"):
        raise HTTPException(status_code=404, detail=f"Unsupported export format: {fmt}")
    db = request.app.state.db
    session = db.get_session(session_id)

    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    # Collect image quality scores.
    images = db.get_session_images(session_id) or []
    col_names = ["id", "session_id", "filename", "full_path", "width", "height",
                 "format", "file_size", "exif_gps_lat", "exif_gps_lon",
                 "focal_length_mm", "orientation_deg", "feature_count",
                 "descriptor_file", "scanned_at"]
    image_rows: List[Dict[str, Any]] = []
    if images:
        for img in images:
            row: Dict[str, Any] = {}
            for i, col in enumerate(col_names):
                if i < len(img):
                    row[col] = img[i]
            image_rows.append(row)

    # Collect pair rows:
    # (id, session_id, image_a, image_b, match_count, inlier_count,
    #  valid_edge, similarity_score, computed_at)
    pairs = db.get_session_pairs(session_id) or []
    pair_list: List[Dict[str, Any]] = []
    for p in pairs:
        pair_list.append({
            "node_a": p[2] if len(p) > 2 else None,
            "node_b": p[3] if len(p) > 3 else None,
            "weight": p[5] if len(p) > 5 else 0,
            "inlier_ratio": p[7] if len(p) > 7 else 0.0,
        })

    # Collect selected subset.
    selected_filenames = db.get_session_selection(session_id) or []

    valid_edges = [p for p in pairs if len(p) > 6 and p[6]]
    readiness_score: Optional[float] = None
    if pairs:
        readiness_score = round(len(valid_edges) / len(pairs), 4)

    # Genuine coverage-graph statistics derived from the persisted pairs.
    import networkx as nx
    from captureiq.dataset.connectivity_graph import CoverageGraphStats

    filenames = [row.get("filename", "") for row in image_rows]
    coverage_graph = nx.Graph()
    coverage_graph.add_nodes_from(filenames)
    coverage_graph.add_edges_from(
        (p[2], p[3]) for p in valid_edges if len(p) > 3
    )
    components = list(nx.connected_components(coverage_graph)) if coverage_graph.number_of_nodes() else []
    inlier_values = [p[5] for p in valid_edges if len(p) > 5]
    ratios = [p[7] for p in valid_edges if len(p) > 7]
    graph_stats = CoverageGraphStats(
        n_images=len(filenames),
        n_edges=len(valid_edges),
        n_components=len(components),
        largest_component_size=max((len(c) for c in components), default=0),
        max_inlier_count=max(inlier_values) if inlier_values else 0,
        min_inlier_count=min(inlier_values) if inlier_values else 0,
        mean_inlier_ratio=(sum(ratios) / len(ratios)) if ratios else 0.0,
        total_inliers=sum(inlier_values),
    )

    from captureiq.dataset.greedy_selector import SelectionResult

    selected_set = set(selected_filenames)
    covered = sum(
        1 for p in valid_edges
        if len(p) > 3 and (p[2] in selected_set or p[3] in selected_set)
    )
    coverage_fraction = (covered / len(valid_edges)) if valid_edges else 0.0
    selection_result = SelectionResult(
        selected_images=list(selected_filenames),
        selection_count=len(selected_filenames),
        final_coverage_frac=round(coverage_fraction, 4),
        total_new_edges=covered,
    )

    metadata: Dict[str, Any] = {
        "session_id": session_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "readiness_score": readiness_score,
    }

    # ---- Dispatch to the correct export module -----------------------
    try:
        if fmt == "csv":
            from captureiq.report import export_csv
            csv_buf = export_csv(
                graph_stats=graph_stats,
                edge_data=pair_list,
                selection_results=[selection_result],
                selector_names=["greedy_coverage"],
                quality_scores=image_rows,
                metadata=metadata,
            )
            out_bytes = csv_buf.getvalue().encode("utf-8")
            media_type = "text/csv; charset=utf-8"
            filename = f"{session_id}_results.csv"
        elif fmt == "json":
            from captureiq.report import export_json
            out_bytes = export_json(
                graph_stats=graph_stats,
                edge_data=pair_list,
                selection_results=[selection_result],
                selector_names=["greedy_coverage"],
                quality_scores=image_rows,
                project_id=session_id,
                metadata=metadata,
            ).encode("utf-8")
            media_type = "application/json"
            filename = f"{session_id}_results.json"
        elif fmt == "html":
            from captureiq.report import export_html
            out_bytes = export_html(
                graph_stats=graph_stats,
                edge_data=pair_list,
                selection_results=[selection_result],
                selector_names=["greedy_coverage"],
                project_id=session_id,
                metadata=metadata,
            ).encode("utf-8")
            media_type = "text/html; charset=utf-8"
            filename = f"{session_id}_report.html"
        elif fmt == "pdf":
            from captureiq.report import export_pdf
            out_bytes = export_pdf(
                graph_stats=graph_stats,
                edge_data=pair_list,
                selection_results=[selection_result],
                selector_names=["greedy_coverage"],
                project_id=session_id,
                metadata=metadata,
            )
            media_type = "application/pdf"
            filename = f"{session_id}_report.pdf"
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported format: {fmt}")

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Export failed ({fmt}): {exc!s}") from exc

    from fastapi.responses import Response as APIResponse
    return APIResponse(
        content=out_bytes,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
