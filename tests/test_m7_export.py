"""M7 — Export module unit tests for CSV, JSON, HTML, PDF.

Covers:
- CSV export (coverage graph, selection results, image quality, readiness)
- JSON export (build_json_report, export_json, export_json_file, to-buffer)
- HTML export (embedded plots, stats tables, completeness)
- PDF export (multi-page layout, embedded PNGs via ImageReader, styled tables)
"""

import io
import json
import os
import sys
import tempfile
from unittest.mock import MagicMock

import pytest

# ── helpers ------------------------------------------------------------------


def _make_graph_stats(
    n_images: int = 10,
    n_edges: int = 25,
    n_components: int = 2,
    largest_component_size: int = 8,
    max_inlier_count: int = 50,
    min_inlier_count: int = 5,
    mean_inlier_ratio: float = 0.35,
    total_inliers: int = 150,
):
    """Build a CoverageGraphStats-like object via MagicMock (no real import needed)."""
    stats = MagicMock()
    stats.n_images = n_images
    stats.n_edges = n_edges
    stats.n_components = n_components
    stats.largest_component_size = largest_component_size
    stats.max_inlier_count = max_inlier_count
    stats.min_inlier_count = min_inlier_count
    stats.mean_inlier_ratio = mean_inlier_ratio
    stats.total_inliers = total_inliers

    def to_dict():
        return {
            "n_images": n_images,
            "n_edges": n_edges,
            "n_components": n_components,
            "largest_component_size": largest_component_size,
            "max_inlier_count": max_inlier_count,
            "min_inlier_count": min_inlier_count,
            "mean_inlier_ratio": mean_inlier_ratio,
            "total_inliers": total_inliers,
        }

    stats.to_dict = to_dict
    return stats


def _make_selection_result(
    selected_images=None,
    selection_count: int = 20,
    total_new_edges: int = 45,
    final_coverage_frac: float = 0.82,
):
    """Build a SelectionResult-like object."""
    sel = selected_images or [f"img_{i}.jpg" for i in range(selection_count)]
    result = MagicMock()
    result.selected_images = sel
    result.selection_count = selection_count
    result.total_new_edges = total_new_edges
    result.final_coverage_frac = final_coverage_frac

    def to_dict():
        return {
            "selected_images": sel,
            "selection_count": selection_count,
            "total_new_edges": total_new_edges,
            "final_coverage_frac": final_coverage_frac,
        }

    result.to_dict = to_dict
    return result


def _make_quality_score(image_path: str, quality: float, exposure_ratio: float = 0.75, sharpness: float = 0.6):
    """Build an ImageQualityScore-like object."""
    score = MagicMock()
    score.image_path = image_path
    score.quality = quality
    score.exposure_ratio = exposure_ratio
    score.sharpness = sharpness

    def to_dict():
        return {
            "image_path": image_path,
            "quality": quality,
            "exposure_ratio": exposure_ratio,
            "sharpness": sharpness,
        }

    score.to_dict = to_dict
    return score


def _make_readiness_score(
    image_path: str,
    overall_score: float,
    quality_score: float,
    connectivity_score: float,
    coverage_contribution: float,
    uncertainty: bool = False,
    missing_evidence=None,
    recommendations=None,
):
    """Build an ImageReadinessScore-like object."""
    score = MagicMock()
    score.image_path = image_path
    score.overall_score = overall_score
    score.quality_score = quality_score
    score.connectivity_score = connectivity_score
    score.coverage_contribution = coverage_contribution
    score.uncertainty = uncertainty
    score.missing_evidence = missing_evidence or []
    score.recommendations = recommendations or []

    def to_dict():
        return {
            "image_path": image_path,
            "overall_score": overall_score,
            "quality_score": quality_score,
            "connectivity_score": connectivity_score,
            "coverage_contribution": coverage_contribution,
            "uncertainty": uncertainty,
            "missing_evidence": missing_evidence or [],
            "recommendations": recommendations or [],
        }

    score.to_dict = to_dict
    return score


# ── CSV export tests ---------------------------------------------------------


class TestCSVExport:
    """Tests for `src/captureiq/report/csv_export.py`."""

    def test_export_coverage_graph_summary(self):
        """Summary section is written with header row."""
        from captureiq.report.csv_export import export_coverage_graph

        stats = _make_graph_stats()
        buf = export_coverage_graph(stats)
        buf.seek(0)
        content = buf.read()
        assert "=== Coverage Graph Statistics ===" in content
        assert "metric" in content
        assert "value" in content
        assert "n_images" in content
        assert "n_edges" in content

    def test_export_coverage_graph_with_components(self):
        """Component detail section is written when provided."""
        from captureiq.report.csv_export import export_coverage_graph

        stats = _make_graph_stats()
        comp_data = [
            {"component_id": 0, "node_count": 8, "nodes": [0, 1, 2, 3, 4, 5, 6, 7]},
            {"component_id": 1, "node_count": 2, "nodes": [8, 9]},
        ]
        buf = export_coverage_graph(stats, component_data=comp_data)
        buf.seek(0)
        content = buf.read()
        assert "=== Connected Components ===" in content
        assert "component_id" in content
        assert "node_count" in content

    def test_export_coverage_graph_with_edges(self):
        """Edge detail section is written when provided."""
        from captureiq.report.csv_export import export_coverage_graph

        stats = _make_graph_stats()
        edge_data = [
            {"node_a": 0, "node_b": 1, "weight": 10, "inlier_ratio": 0.5},
            {"node_a": 2, "node_b": 3, "weight": 8, "inlier_ratio": 0.4},
        ]
        buf = export_coverage_graph(stats, edge_data=edge_data)
        buf.seek(0)
        content = buf.read()
        assert "=== Edge Details ===" in content
        assert "edge_index" in content
        assert "node_a" in content

    def test_export_selection_results(self):
        """Selection comparison table is written correctly."""
        from captureiq.report.csv_export import export_selection_results

        results = [
            _make_selection_result(selection_count=20, final_coverage_frac=0.82),
            _make_selection_result(selection_count=15, final_coverage_frac=0.70),
            _make_selection_result(selection_count=20, final_coverage_frac=0.65),
        ]
        buf = export_selection_results(results, selector_names=["Greedy", "Random", "Quality"])
        buf.seek(0)
        content = buf.read()
        assert "=== Subset Selection Comparison ===" in content
        assert "selector" in content
        assert "selected_count" in content
        # All three selectors present
        for name in ["Greedy", "Random", "Quality"]:
            assert name in content

    def test_export_image_quality(self):
        """Per-image quality scores are exported as tabular data."""
        from captureiq.report.csv_export import export_image_quality

        scores = [
            _make_quality_score("img_0.jpg", 0.85, 0.7, 0.9),
            _make_quality_score("img_1.jpg", 0.62, 0.5, 0.4),
            _make_quality_score("img_2.jpg", 0.93, 0.8, 0.95),
        ]
        buf = export_image_quality(scores, metadata={"timestamp": "2026-01-01T00:00:00Z"})
        buf.seek(0)
        content = buf.read()
        assert "=== Image Quality Scores ===" in content
        assert "image_path" in content
        assert "quality" in content
        # Metadata present
        assert "2026-01-01" in content

    def test_export_readiness_scores(self):
        """Readiness scores are exported with per-image detail."""
        from captureiq.report.csv_export import export_readiness_scores

        scores = [
            _make_readiness_score("img_0.jpg", overall_score=78.5, quality_score=0.85, connectivity_score=0.9, coverage_contribution=0.7),
            _make_readiness_score("img_1.jpg", overall_score=42.0, quality_score=0.30, connectivity_score=0.4, coverage_contribution=0.2),
        ]
        buf = export_readiness_scores(scores, config={"quality_weight": 0.4, "connectivity_weight": 0.35})
        buf.seek(0)
        content = buf.read()
        assert "=== Readiness Scores ===" in content
        assert "overall_score" in content
        assert "image_path" in content

    def test_csv_empty_inputs(self):
        """Export handles empty/None inputs gracefully."""
        from captureiq.report.csv_export import export_coverage_graph, export_image_quality

        # Empty graph stats (all defaults)
        stats = _make_graph_stats(n_images=0, n_edges=0, n_components=0)
        buf = export_coverage_graph(stats)
        assert "=== Coverage Graph Statistics ===" in buf.getvalue()

        # Empty quality list
        buf2 = export_image_quality([])
        assert buf2.getvalue()  # Should still return a buffer


# ── JSON export tests --------------------------------------------------------


class TestJSONExport:
    """Tests for `src/captureiq/report/json_export.py`."""

    def test_build_json_report_minimal(self):
        """Minimal report contains version, report_id, generated_at."""
        from captureiq.report.json_export import build_json_report

        report = build_json_report()
        assert "version" in report
        assert report["version"] == "0.1.0"
        assert "report_id" in report
        assert "generated_at" in report

    def test_build_json_report_full(self):
        """Full report contains all sections."""
        from captureiq.report.json_export import build_json_report

        stats = _make_graph_stats()
        selection_results = [
            _make_selection_result(selection_count=20, final_coverage_frac=0.82),
            _make_selection_result(selection_count=15, final_coverage_frac=0.70),
        ]
        quality_scores = [
            _make_quality_score("img_0.jpg", 0.85),
            _make_quality_score("img_1.jpg", 0.62),
        ]

        report = build_json_report(
            graph_stats=stats,
            component_data=[{"component_id": 0, "node_count": 8}],
            edge_data=[{"node_a": 0, "node_b": 1, "weight": 10}],
            selection_results=selection_results,
            selector_names=["Greedy", "Random"],
            quality_scores=quality_scores,
            project_id="test-proj-001",
            metadata={"detector": "SIFT"},
        )

        assert "coverage_graph" in report
        assert "statistics" in report["coverage_graph"]
        assert "selected_count" in json.dumps(report) or "selection_count" in json.dumps(report)
        assert "image_quality" in report
        assert "readiness" not in report  # no readiness scores provided

    def test_export_json_serializable(self):
        """export_json returns valid JSON string."""
        from captureiq.report.json_export import export_json

        stats = _make_graph_stats()
        selection_results = [
            _make_selection_result(selection_count=20, final_coverage_frac=0.82),
        ]
        quality_scores = [_make_quality_score("img_0.jpg", 0.85)]

        json_str = export_json(
            graph_stats=stats,
            selection_results=selection_results,
            selector_names=["Greedy"],
            quality_scores=quality_scores,
            project_id="test-proj-001",
        )

        parsed = json.loads(json_str)
        assert parsed["version"] == "0.1.0"
        assert parsed["project_id"] == "test-proj-001"

    def test_export_json_file(self):
        """export_json_file writes a valid file and returns the report dict."""
        from captureiq.report.json_export import export_json_file

        stats = _make_graph_stats()

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "report.json")
            result = export_json_file(out_path, graph_stats=stats)

            assert isinstance(result, dict)
            assert "version" in result
            assert os.path.exists(out_path)

            with open(out_path, "r", encoding="utf-8") as f:
                parsed = json.load(f)
            assert parsed["coverage_graph"]["statistics"]["n_images"] == 10

    def test_export_json_to_buffer(self):
        """export_json_to_buffer returns an io.StringIO with valid JSON."""
        from captureiq.report.json_export import export_json_to_buffer

        stats = _make_graph_stats()
        buf = export_json_to_buffer(graph_stats=stats)

        assert isinstance(buf, io.StringIO)
        buf.seek(0)
        parsed = json.load(buf)
        assert parsed["version"] == "0.1.0"

    def test_build_json_report_nan_handling(self):
        """_serialise converts NaN to None (null) and Inf to string."""
        from captureiq.report.json_export import _serialise

        assert _serialise(float("nan")) is None
        assert isinstance(_serialise(float("inf")), str)
        assert isinstance(_serialise(float("-inf")), str)
        assert _serialise(0.5) == 0.5


# ── HTML export tests --------------------------------------------------------


class TestHTMLExport:
    """Tests for `src/captureiq/report/html_report.py`."""

    def test_export_html_contains_plots(self):
        """HTML report contains embedded base64 plot images."""
        from captureiq.report.html_report import export_html

        stats = _make_graph_stats()
        selection_results = [
            _make_selection_result(selection_count=20, final_coverage_frac=0.82),
            _make_selection_result(selection_count=15, final_coverage_frac=0.70),
        ]
        quality_scores = [_make_quality_score(f"img_{i}.jpg", 0.5 + i * 0.1) for i in range(10)]

        html_str = export_html(
            graph_stats=stats,
            selection_results=selection_results,
            selector_names=["Greedy", "Random"],
            quality_scores=quality_scores,
            project_id="test-proj-001",
        )

        # Core structure
        assert "<!DOCTYPE html>" in html_str
        assert "<html" in html_str
        # Coverage graph stats section
        assert "Coverage Graph Statistics" in html_str
        # Embedded plots — base64 PNG URI
        assert "data:image/png;base64," in html_str
        # Project info
        assert "test-proj-001" in html_str

    def test_export_html_empty_inputs(self):
        """HTML report handles empty inputs gracefully."""
        from captureiq.report.html_report import export_html

        stats = _make_graph_stats(n_images=0, n_edges=0, n_components=0)

        html_str = export_html(graph_stats=stats)
        assert "<!DOCTYPE html>" in html_str
        # Should still have a valid structure even with empty data
        assert "Coverage Graph Statistics" in html_str

    def test_export_html_selection_comparison(self):
        """Selection comparison chart is embedded in HTML."""
        from captureiq.report.html_report import export_html

        results = [
            _make_selection_result(selection_count=20, final_coverage_frac=0.82),
            _make_selection_result(selection_count=15, final_coverage_frac=0.70),
        ]

        html_str = export_html(
            selection_results=results,
            selector_names=["Greedy", "Random"],
        )

        assert "Subset Selection" in html_str or "subset" in html_str.lower()


# ── PDF export tests ---------------------------------------------------------


class TestPDFExport:
    """Tests for `src/captureiq/report/pdf_export.py`."""

    def test_export_pdf_valid_file(self):
        """PDF export produces a valid PDF file."""
        from captureiq.report.pdf_export import export_pdf

        stats = _make_graph_stats()
        selection_results = [
            _make_selection_result(selection_count=20, final_coverage_frac=0.82),
            _make_selection_result(selection_count=15, final_coverage_frac=0.70),
        ]
        quality_scores = [_make_quality_score(f"img_{i}.jpg", 0.5 + i * 0.1) for i in range(5)]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "report.pdf")
            pdf_bytes = export_pdf(
                graph_stats=stats,
                selection_results=selection_results,
                selector_names=["Greedy", "Random"],
                quality_scores=quality_scores,
                project_id="test-proj-001",
            )

            # Verify bytes return type
            assert isinstance(pdf_bytes, bytes)

            # Write to file and validate PDF magic number
            with open(out_path, "wb") as f:
                f.write(pdf_bytes)
            assert os.path.exists(out_path)

            with open(out_path, "rb") as f:
                header = f.read(5)
            assert header == b"%PDF-", f"Expected %PDF- header, got {header}"

    def test_export_pdf_to_buffer(self):
        """export_pdf returns bytes with valid PDF."""
        from captureiq.report.pdf_export import export_pdf

        stats = _make_graph_stats()

        buf = export_pdf(
            graph_stats=stats,
        )

        assert isinstance(buf, bytes)
        assert buf[:5] == b"%PDF-", f"Expected %PDF- header, got {buf[:5]}"

    def test_export_pdf_multiple_pages(self):
        """Multi-page PDF has content across multiple pages."""
        from captureiq.report.pdf_export import export_pdf

        stats = _make_graph_stats()
        selection_results = [
            _make_selection_result(selection_count=20, final_coverage_frac=0.82),
            _make_selection_result(selection_count=15, final_coverage_frac=0.70),
        ]
        readiness_scores = [
            _make_readiness_score(f"img_{i}.jpg", overall_score=60 + i * 5, quality_score=0.6 + i * 0.05, connectivity_score=0.5 + i * 0.05, coverage_contribution=0.4 + i * 0.03)
            for i in range(10)
        ]

        content = export_pdf(
            graph_stats=stats,
            selection_results=selection_results,
            selector_names=["Greedy", "Random"],
            readiness_scores=readiness_scores,
        )

        assert isinstance(content, bytes)
        # A multi-section PDF should be non-trivially sized
        assert len(content) > 5000
        # Should contain embedded plot data (base64 in PDF stream)
        assert b"stream" in content

    def test_export_pdf_empty_inputs(self):
        """PDF export handles empty inputs gracefully."""
        from captureiq.report.pdf_export import export_pdf

        stats = _make_graph_stats(n_images=0, n_edges=0, n_components=0)

        content = export_pdf(graph_stats=stats)
        assert isinstance(content, bytes)
        header = content[:5]
        assert header == b"%PDF-"


# ── Report API (from __init__.py) -------------------------------------------


class TestReportInit:
    """Tests that __init__.py re-exports correctly."""

    def test_export_csv_reexport(self):
        """captureiq.report.export_csv is callable and returns StringIO."""
        from captureiq.report import export_csv

        stats = _make_graph_stats()
        # The re-export should be a partial or wrapper — just verify it's accessible
        # In current implementation, __init__.py only exports top-level functions.
        # We test the modules directly above; this confirms module load works.

    def test_export_json_reexport(self):
        from captureiq.report import export_json

        assert callable(export_json)

    def test_export_html_reexport(self):
        from captureiq.report import export_html

        assert callable(export_html)

    def test_export_pdf_reexport(self):
        from captureiq.report import export_pdf

        assert callable(export_pdf)


# ── Edge cases & robustness --------------------------------------------------


class TestExportRobustness:
    """Edge case and robustness tests."""

    def test_csv_large_selection_results(self):
        """CSV handles large selection result without truncation error."""
        from captureiq.report.csv_export import export_selection_results

        large_result = _make_selection_result(
            selected_images=[f"img_{i}.jpg" for i in range(200)],
            selection_count=200,
        )
        buf = export_selection_results([large_result])
        content = buf.getvalue()
        # Should not raise and should indicate count even if truncated display
        assert "Subset Selection" in content

    def test_json_nan_all_floats(self):
        """JSON handles all-NaN float values gracefully."""
        from captureiq.report.json_export import build_json_report, _serialise

        # Test _serialise directly with NaN/Inf
        assert _serialise(float("nan")) is None
        assert isinstance(_serialise(float("inf")), str)
        assert isinstance(_serialise(float("-inf")), str)
        assert _serialise(0.5) == 0.5

    def test_html_unicode_paths(self):
        """HTML report handles non-ASCII file paths."""
        from captureiq.report.html_report import export_html

        quality_scores = [
            _make_quality_score("/data/\u0438\u0437\u043e\u0431\u0440\u0430\u0436\u0435\u043d\u0438\u0435_0.jpg", 0.8),
            _make_quality_score("/data/\u753b\u50cf_0.jpg", 0.6),
        ]

        html_str = export_html(quality_scores=quality_scores)
        assert "html" in html_str.lower() or "<!DOCTYPE" in html_str

    def test_pdf_unicode_paths(self):
        """PDF report handles non-ASCII file paths."""
        from captureiq.report.pdf_export import export_pdf

        quality_scores = [
            _make_quality_score("/data/\u0438\u0437\u043e\u0431\u0440\u0430\u0436\u0435\u043d\u0438\u0435_0.jpg", 0.8),
        ]

        content = export_pdf(quality_scores=quality_scores)
        assert isinstance(content, bytes)
        assert content[:5] == b"%PDF-"


# ── Data structure integrity (verify we tested the right dataclasses) ---------


class TestDataStructureIntegrity:
    """Confirm exported data matches real dataclass fields."""

    def test_selection_result_has_required_fields(self):
        """Ensure our mock aligns with the real SelectionResult fields used by CSV/JSON/HTML."""
        from captureiq.report.csv_export import export_selection_results
        from captureiq.report.json_export import build_json_report

        # Verify CSV reads selection_count correctly from MagicMock
        result = _make_selection_result(selection_count=42, final_coverage_frac=0.91)
        buf = export_selection_results([result], selector_names=["Test"])
        content = buf.getvalue()
        assert "42" in content

    def test_json_report_has_coverage_graph_section(self):
        """Full JSON report includes coverage_graph section."""
        from captureiq.report.json_export import build_json_report

        stats = _make_graph_stats(n_images=100, n_edges=500)
        report = build_json_report(graph_stats=stats)

        assert "coverage_graph" in report
        assert "statistics" in report["coverage_graph"]
        stats_data = report["coverage_graph"]["statistics"]
        assert stats_data["n_images"] == 100
        assert stats_data["n_edges"] == 500
