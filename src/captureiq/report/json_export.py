"""JSON export for CaptureIQ3D analysis results.

Produces a comprehensive JSON report containing coverage graph statistics,
subset selection comparison data, image quality scores, and readiness scores.
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from io import StringIO
from typing import Any, Dict, List, Optional, Sequence


def _serialise(obj: Any) -> Any:
    """Convert dataclass/complex objects to JSON-serialisable dict."""
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "__dataclass_fields__"):
        import dataclasses
        result = {}
        for field in dataclasses.fields(obj):
            val = getattr(obj, field.name)
            if isinstance(val, set):
                result[field.name] = sorted(list(val))
            else:
                result[field.name] = _serialise(val)
        return result
    if isinstance(obj, (list, tuple)):
        return [_serialise(i) for i in obj]
    if isinstance(obj, dict):
        return {k: _serialise(v) for k, v in obj.items()}
    if isinstance(obj, set):
        return sorted(list(obj))
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return {k: _serialise(v) for k, v in vars(obj).items() if not k.startswith("_")}
    # Handle NaN/Inf from float arithmetic
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            return str(obj)
        return obj
    return obj


def build_json_report(
    graph_stats: Optional[Any] = None,
    component_data: Optional[List[Dict[str, Any]]] = None,
    edge_data: Optional[List[Dict[str, Any]]] = None,
    selection_results: Optional[Sequence[Any]] = None,
    selector_names: Optional[List[str]] = None,
    quality_scores: Optional[Sequence[Any]] = None,
    readiness_scores: Optional[Sequence[Any]] = None,
    readiness_config: Optional[Dict[str, Any]] = None,
    project_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a comprehensive JSON report structure.

    Parameters
    ----------
    graph_stats : CoverageGraphStats or dict-like, optional
    component_data : list[dict], optional
    edge_data : list[dict], optional
    selection_results : sequence of SelectionResult-like, optional
    selector_names : list[str], optional
    quality_scores : sequence, optional
    readiness_scores : sequence, optional
    readiness_config : dict, optional
    project_id : str, optional
        Project identifier for the report.
    metadata : dict, optional
        Additional metadata fields to include.

    Returns
    -------
    dict
        The complete JSON-serialisable report.
    """
    report: Dict[str, Any] = {
        "version": "0.1.0",
        "report_id": str(uuid.uuid4()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    if project_id:
        report["project_id"] = project_id

    if metadata:
        report["metadata"] = _serialise(metadata)

    # Coverage graph section
    if graph_stats is not None:
        report["coverage_graph"] = {
            "statistics": _serialise(graph_stats),
        }
        if component_data is not None:
            report["coverage_graph"]["connected_components"] = _serialise(component_data)
        if edge_data is not None:
            report["coverage_graph"]["edges"] = _serialise(edge_data)

    # Subset selection comparison
    if selection_results is not None and len(selection_results) > 0:
        selectors = []
        names = selector_names or [f"Selector {i+1}" for i in range(len(selection_results))]
        for name, result in zip(names, selection_results):
            selectors.append({
                "name": name,
                "result": _serialise(result),
            })
        report["selection_comparison"] = {
            "selectors": selectors,
        }

    # Image quality scores
    if quality_scores is not None and len(quality_scores) > 0:
        report["image_quality"] = {
            "scores": _serialise(quality_scores),
        }

    # Readiness scores
    if readiness_scores is not None and len(readiness_scores) > 0:
        readiness_entry: Dict[str, Any] = {
            "scores": _serialise(readiness_scores),
        }
        if readiness_config is not None:
            readiness_entry["config"] = _serialise(readiness_config)
        report["readiness"] = readiness_entry

    return report


def export_json(
    graph_stats: Optional[Any] = None,
    component_data: Optional[List[Dict[str, Any]]] = None,
    edge_data: Optional[List[Dict[str, Any]]] = None,
    selection_results: Optional[Sequence[Any]] = None,
    selector_names: Optional[List[str]] = None,
    quality_scores: Optional[Sequence[Any]] = None,
    readiness_scores: Optional[Sequence[Any]] = None,
    readiness_config: Optional[Dict[str, Any]] = None,
    project_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Export results to a JSON string.

    All parameters mirror :func:`build_json_report`.

    Returns
    -------
    str
        Compact JSON string of the full report.
    """
    report = build_json_report(
        graph_stats=graph_stats,
        component_data=component_data,
        edge_data=edge_data,
        selection_results=selection_results,
        selector_names=selector_names,
        quality_scores=quality_scores,
        readiness_scores=readiness_scores,
        readiness_config=readiness_config,
        project_id=project_id,
        metadata=metadata,
    )
    return json.dumps(report, indent=2, default=str)


def export_json_file(
    output_path: str,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Write a JSON report directly to a file.

    Parameters
    ----------
    output_path : str
        Destination file path.
    **kwargs
        Passed to :func:`build_json_report`.

    Returns
    -------
    dict
        The serialised report (also written to file).
    """
    import os

    report = build_json_report(**kwargs)
    out = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    return report


def export_json_to_buffer(
    graph_stats: Optional[Any] = None,
    component_data: Optional[List[Dict[str, Any]]] = None,
    edge_data: Optional[List[Dict[str, Any]]] = None,
    selection_results: Optional[Sequence[Any]] = None,
    selector_names: Optional[List[str]] = None,
    quality_scores: Optional[Sequence[Any]] = None,
    readiness_scores: Optional[Sequence[Any]] = None,
    readiness_config: Optional[Dict[str, Any]] = None,
    project_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> StringIO:
    """Export to a StringIO buffer (in-memory file-like object).

    Mirrors :func:`export_json` but returns a buffered object suitable
    for FastAPI StreamingResponse or test assertions.
    """
    text = export_json(
        graph_stats=graph_stats,
        component_data=component_data,
        edge_data=edge_data,
        selection_results=selection_results,
        selector_names=selector_names,
        quality_scores=quality_scores,
        readiness_scores=readiness_scores,
        readiness_config=readiness_config,
        project_id=project_id,
        metadata=metadata,
    )
    buf = StringIO(text)
    return buf
