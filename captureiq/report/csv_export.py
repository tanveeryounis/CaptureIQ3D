"""CSV export for CaptureIQ3D analysis results.

Provides tabular CSV exports of:
- Coverage graph statistics
- Subset selection results (greedy, random, quality-only)
- Image quality scores
- Readiness scoring data
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence


def _safe_csv_value(value: Any) -> Any:
    """Neutralise spreadsheet formula prefixes in string export values."""
    if isinstance(value, str):
        stripped = value.lstrip()
        if stripped.startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + value
    return value


class _SafeCsvWriter:
    """Wrap csv.writer so every exported cell is formula-neutralised."""

    def __init__(self, writer: Any) -> None:
        self._writer = writer

    def writerow(self, row: Sequence[Any]) -> None:
        self._writer.writerow([_safe_csv_value(value) for value in row])

    def writerows(self, rows: Sequence[Sequence[Any]]) -> None:
        for row in rows:
            self.writerow(row)


def _to_serializable(obj: Any) -> Any:
    """Recursively convert dataclass/complex types to JSON-serialisable primitives."""
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _to_serializable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(i) for i in obj]
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        return {k: _to_serializable(v) for k, v in vars(obj).items() if not k.startswith("_")}
    return obj


def export_coverage_graph(
    graph_stats: Any,
    component_data: Optional[List[Dict[str, Any]]] = None,
    edge_data: Optional[List[Dict[str, Any]]] = None,
) -> io.StringIO:
    """Export coverage graph statistics and optional detailed data to CSV.

    Parameters
    ----------
    graph_stats : CoverageGraphStats or dict-like
        Summary statistics from the coverage graph.
    component_data : list[dict] | None
        Per-connected-component detail rows.
    edge_data : list[dict] | None
        Per-edge detail rows (u, v, weight, inlier_ratio).

    Returns
    -------
    io.StringIO
        CSV content as a string buffer.
    """
    buf = io.StringIO()
    writer = _SafeCsvWriter(csv.writer(buf))

    # --- Summary section ---
    stats = _to_serializable(graph_stats)
    writer.writerow(["=== Coverage Graph Statistics ==="])
    writer.writerow(["metric", "value"])
    for key, val in stats.items():
        if isinstance(val, float):
            val = round(val, 6)
        writer.writerow([key, val])

    # --- Component detail ---
    if component_data:
        writer.writerow([])
        writer.writerow(["=== Connected Components ==="])
        writer.writerow(["component_id", "node_count", "nodes"])
        for comp in component_data:
            nodes_str = ";".join(str(n) for n in sorted(comp.get("nodes", [])))
            writer.writerow([comp["component_id"], comp["node_count"], nodes_str])

    # --- Edge detail ---
    if edge_data:
        writer.writerow([])
        writer.writerow(["=== Edge Details ==="])
        writer.writerow(["edge_index", "node_a", "node_b", "weight", "inlier_ratio"])
        for i, edge in enumerate(edge_data):
            writer.writerow([i, edge.get("node_a", ""), edge.get("node_b", ""),
                             edge.get("weight", 0), edge.get("inlier_ratio", "")])

    buf.seek(0)
    return buf


def export_selection_results(
    results: Sequence[Any],
    selector_names: Optional[List[str]] = None,
) -> io.StringIO:
    """Export subset selection comparison data to CSV.

    Parameters
    ----------
    results : sequence of SelectionResult-like objects
        Results from one or more selectors (greedy, random, quality-only).
    selector_names : list[str] | None
        Names for each result. Defaults to ``Selector N``.

    Returns
    -------
    io.StringIO
    """
    names = selector_names or [f"Selector {i+1}" for i in range(len(results))]

    buf = io.StringIO()
    writer = _SafeCsvWriter(csv.writer(buf))

    writer.writerow(["=== Subset Selection Comparison ==="])
    header = ["selector", "selected_count", "coverage_fraction", "total_new_edges"]
    writer.writerow(header)

    for name, result in zip(names, results):
        r = _to_serializable(result)
        selected_imgs = r.get("selected_images", [])
        if isinstance(selected_imgs, (list, tuple)):
            imgs_str = ";".join(str(i) for i in selected_imgs[:50])  # cap display
            if len(selected_imgs) > 50:
                imgs_str += f";... ({len(selected_imgs)} total)"
        else:
            imgs_str = str(selected_imgs)

        writer.writerow([
            name,
            r.get("selection_count", len(selected_imgs)),
            r.get("final_coverage_frac", ""),
            r.get("total_new_edges", ""),
            imgs_str,
        ])

    buf.seek(0)
    return buf


def export_image_quality(
    quality_scores: Sequence[Any],
    metadata: Optional[Dict[str, Any]] = None,
) -> io.StringIO:
    """Export per-image quality scores to CSV.

    Parameters
    ----------
    quality_scores : sequence of ImageQualityScore-like or dict-like objects
        Per-image quality metrics.
    metadata : dict | None
        Optional export metadata (e.g., timestamp, config).

    Returns
    -------
    io.StringIO
    """
    buf = io.StringIO()
    writer = _SafeCsvWriter(csv.writer(buf))

    if metadata:
        writer.writerow(["=== Export Metadata ==="])
        for k, v in metadata.items():
            writer.writerow([k, v])
        writer.writerow([])

    writer.writerow(["=== Image Quality Scores ==="])
    # Flatten all fields dynamically from first row
    if quality_scores:
        sample = _to_serializable(quality_scores[0])
        fields = [k for k in sample.keys()]
        writer.writerow(fields)
        for sq in quality_scores:
            row = _to_serializable(sq)
            # Ensure floats are rounded for CSV readability
            clean_row = []
            for f in fields:
                val = row.get(f, "")
                if isinstance(val, float):
                    val = round(val, 6)
                clean_row.append(val)
            writer.writerow(clean_row)

    buf.seek(0)
    return buf


def export_readiness_scores(
    scores: Sequence[Any],
    config: Optional[Dict[str, Any]] = None,
) -> io.StringIO:
    """Export readiness scoring to CSV.

    Parameters
    ----------
    scores : sequence of readiness score dicts or objects with ``to_dict``
    config : dict | None
        ReadinessConfig snapshot for reference.

    Returns
    -------
    io.StringIO
    """
    buf = io.StringIO()
    writer = _SafeCsvWriter(csv.writer(buf))

    if config:
        writer.writerow(["=== Readiness Config ==="])
        for k, v in config.items():
            writer.writerow([k, v])
        writer.writerow([])

    writer.writerow(["=== Readiness Scores ==="])
    if scores:
        sample = _to_serializable(scores[0])
        fields = [k for k in sample.keys() if not k.startswith("_")]
        writer.writerow(fields)
        for entry in scores:
            row = _to_serializable(entry)
            clean_row = []
            for f in fields:
                val = row.get(f, "")
                if isinstance(val, float):
                    val = round(val, 6)
                clean_row.append(val)
            writer.writerow(clean_row)

    buf.seek(0)
    return buf


def export_csv(
    graph_stats: Optional[Any] = None,
    component_data: Optional[List[Dict[str, Any]]] = None,
    edge_data: Optional[List[Dict[str, Any]]] = None,
    selection_results: Optional[Sequence[Any]] = None,
    selector_names: Optional[List[str]] = None,
    quality_scores: Optional[Sequence[Any]] = None,
    readiness_scores: Optional[Sequence[Any]] = None,
    readiness_config: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> io.StringIO:
    """Convenience wrapper that generates a full CSV report.

    Parameters
    ----------
    graph_stats : CoverageGraphStats or dict-like, optional
        Coverage graph summary statistics.
    component_data : list[dict], optional
        Per-connected-component detail.
    edge_data : list[dict], optional
        Per-edge detail.
    selection_results : sequence of SelectionResult-like, optional
        Subset selection results from multiple selectors.
    selector_names : list[str], optional
        Human-readable names for each selector result.
    quality_scores : sequence, optional
        Per-image quality scores.
    readiness_scores : sequence, optional
        Readiness scoring entries.
    readiness_config : dict, optional
        ReadinessConfig snapshot.
    metadata : dict, optional
        General export metadata (timestamp, version, etc.).

    Returns
    -------
    io.StringIO
    """
    parts: List[io.StringIO] = []

    if graph_stats is not None:
        parts.append(export_coverage_graph(graph_stats, component_data, edge_data))

    if selection_results is not None:
        parts.append(export_selection_results(selection_results, selector_names))

    if quality_scores is not None:
        parts.append(export_image_quality(quality_scores, metadata))

    if readiness_scores is not None:
        parts.append(export_readiness_scores(readiness_scores, readiness_config or metadata))

    # Merge all sections
    buf = io.StringIO()
    for p in parts:
        buf.write(p.getvalue())
        buf.write("\n")
    buf.seek(0)
    return buf
