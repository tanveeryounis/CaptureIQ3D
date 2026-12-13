"""PDF report generation for CaptureIQ3D analysis results.

Produces a multi-page PDF report containing:
- Coverage graph statistics (tabular)
- Connected components summary
- Subset selection comparison with embedded matplotlib figures
- Image quality distribution histogram
- Readiness score bar chart

Uses ReportLab for PDF generation and matplotlib for plot rendering,
all on CPU-only Agg backend.
"""

from __future__ import annotations

import io
import uuid
import base64
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence


def _render_plot_to_bytes(plot_func) -> bytes:
    """Execute a matplotlib plotting function and return PNG bytes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    plot_func(buf)
    png_bytes = buf.getvalue()
    buf.close()
    # Close any open figures to avoid memory leaks
    plt.close("all")
    return png_bytes


def _inject_png_to_pdf(pdf_buf: io.BytesIO, png_bytes: bytes) -> None:
    """Inject an embedded PNG image into the current ReportLab flow."""
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import SimpleDocTemplate

    # Write current buffer position to temp
    img_reader = ImageReader(io.BytesIO(png_bytes))
    width, height = img_reader.getSize()
    # Scale down if too wide for A4 (595 pt usable)
    max_width = 500.0
    scale = min(max_width / width, 1.0) if width > max_width else 1.0
    from reportlab.platypus import Image as RLImage
    rl_img = RLImage(io.BytesIO(png_bytes), width=max_width, height=height * scale)
    pdf_buf._doc.flowable(rl_img, showOnPage=False)


# ---------------------------------------------------------------------------
# Plot generators — each produces a figure on the given buffer
# ---------------------------------------------------------------------------

def _plot_coverage_summary(stats: Any, buf: io.BytesIO) -> None:
    """Bar chart of coverage graph statistics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = stats.to_dict() if hasattr(stats, "to_dict") else dict(stats)

    labels: List[str] = []
    values: List[float] = []
    for k, v in data.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            labels.append(k.replace("_", " ").title())
            values.append(float(v))

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.bar(range(len(labels)), values, color="#4C72B0")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Value")
    ax.set_title("Coverage Graph Statistics")
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)


def _plot_selection_comparison(results: Sequence[Any], names: List[str]) -> bytes:
    """Comparison chart of subset selection results as PNG bytes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))

    metrics: List[str] = []
    values_count: List[float] = []
    values_cover: List[float] = []

    for result in results:
        r = result.to_dict() if hasattr(result, "to_dict") else {k: v for k, v in vars(result).items()}
        count = r.get("selection_count", 0)
        cover = r.get("final_coverage_frac", 0.0)
        metrics.append(r.get("selector_name", names.pop(0) if names else "Unknown"))
        values_count.append(float(count))
        values_cover.append(float(cover))

    x = range(len(metrics))
    width = 0.35

    ax1.bar(x, values_count, width, label="Selected count", color="#4C72B0")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(metrics, rotation=30, ha="right")
    ax1.set_ylabel("Count")
    ax1.set_title("Subset Selection — Count")
    ax1.legend()

    ax2.bar(x, values_cover, width, label="Coverage fraction", color="#DD8452")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(metrics, rotation=30, ha="right")
    ax2.set_ylabel("Fraction")
    ax2.set_title("Subset Selection — Coverage")
    ax2.legend()

    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _plot_quality_distribution(scores: Sequence[Any], buf: io.BytesIO) -> None:
    """Histogram of image quality scores."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = []
    for s in scores:
        if hasattr(s, "to_dict"):
            d = s.to_dict()
        else:
            d = {k: v for k, v in vars(s).items()}
        q = d.get("quality", d.get("exposure_ratio", None))
        if q is not None:
            values.append(float(q))

    if not values:
        return

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(values, bins=20, color="#55A868", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Quality Score")
    ax.set_ylabel("Count")
    ax.set_title("Image Quality Distribution")
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)


def _plot_readiness_scores(scores: Sequence[Any], buf: io.BytesIO) -> None:
    """Bar chart of readiness scores per image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels: List[str] = []
    values: List[float] = []
    for s in scores:
        if hasattr(s, "to_dict"):
            d = s.to_dict()
        else:
            d = {k: v for k, v in vars(s).items()}
        val = d.get("overall_score", d.get("score", None))
        if val is not None:
            img_path = d.get("image_path", d.get("path", "Unknown"))
            labels.append(str(img_path).split("/")[-1].split("\\")[-1][:20])
            values.append(float(val))

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.4), 3.5))
    colors = ["#DD4444" if v < 50 else "#DD8452" if v < 75 else "#55A868" for v in values]
    ax.barh(range(len(labels)), values, color=colors)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Readiness Score")
    ax.set_title("Image Readiness Scores")
    ax.set_xlim(0, 100)
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# ReportLab styles and layout helpers
# ---------------------------------------------------------------------------

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
)


def _make_table(style: Any, data: List[List[Any]]) -> Table:
    """Create a styled ReportLab table."""
    table = Table(data, repeatRows=1)
    table.setStyle(style)
    return table


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def export_pdf(
    graph_stats: Optional[Any] = None,
    component_data: Optional[List[Dict[str, Any]]] = None,
    edge_data: Optional[List[Dict[str, Any]]] = None,
    selection_results: Optional[Sequence[Any]] = None,
    selector_names: Optional[List[str]] = None,
    quality_scores: Optional[Sequence[Any]] = None,
    readiness_scores: Optional[Sequence[Any]] = None,
    project_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Generate a self-contained PDF report.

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
    quality_scores : sequence, optional
        Per-image quality scores.
    readiness_scores : sequence, optional
        Readiness scoring entries.
    project_id : str, optional
    metadata : dict, optional

    Returns
    -------
    bytes
        Complete PDF document as raw bytes.
    """
    from reportlab.lib.utils import ImageReader

    title = f"CaptureIQ3D Report" + (f" — {project_id}" if project_id else "")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Build in a BytesIO buffer so we can return bytes directly
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=50, bottomMargin=50)
    styles = getSampleStyleSheet()

    heading_style = ParagraphStyle(
        "Heading2Custom", parent=styles["Heading2"],
        fontSize=16, spaceAfter=6, textColor=colors.HexColor("#4C72B0"),
    )
    sub_style = ParagraphStyle(
        "SubStyle", parent=styles["Normal"],
        fontSize=10, spaceAfter=8, textColor=colors.HexColor("#555555"),
    )
    table_header_style = ParagraphStyle(
        "TableHeader", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=9, textColor=colors.white,
        alignment=0, backColor=colors.HexColor("#4C72B0"),
    )
    table_cell_style = ParagraphStyle(
        "TableCell", parent=styles["Normal"],
        fontName="Helvetica", fontSize=8, textColor=colors.black,
    )

    elements: Any = []

    # Title page content
    elements.append(Paragraph(title, styles["Title"]))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(f"Generated: {now}", sub_style))
    if project_id:
        elements.append(Paragraph(f"Project ID: <b>{project_id}</b>", sub_style))
    if metadata:
        for k, v in metadata.items():
            val_str = str(v) if not isinstance(v, (str, int, float, bool)) else v
            elements.append(Paragraph(f"{k}: {val_str}", sub_style))
    elements.append(Spacer(1, 24))

    # --- Coverage Graph Stats ---
    if graph_stats is not None:
        elements.append(Paragraph("Coverage Graph Statistics", heading_style))
        data = graph_stats.to_dict() if hasattr(graph_stats, "to_dict") else {k: v for k, v in vars(graph_stats).items()}

        # Table
        header = [Paragraph("Metric", table_header_style), Paragraph("Value", table_header_style)]
        rows = [header]
        for k, v in data.items():
            val_str = str(round(v, 6)) if isinstance(v, float) else str(v)
            rows.append([Paragraph(k, table_cell_style), Paragraph(val_str, table_cell_style)])
        tstyle = TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F0F4F8")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
        elements.append(_make_table(tstyle, rows))
        elements.append(Spacer(1, 8))

    # --- Connected Components ---
    if component_data:
        elements.append(Paragraph("Connected Components", heading_style))
        header = [Paragraph("#", table_header_style), Paragraph("Node Count", table_header_style), Paragraph("Nodes", table_header_style)]
        comp_rows = [header]
        for i, comp in enumerate(component_data):
            nodes_str = "; ".join(str(n) for n in sorted(comp.get("nodes", [])))[:200]  # truncate long lists
            node_count = comp.get("node_count", len(comp.get("nodes", [])))
            comp_rows.append([
                Paragraph(str(i + 1), table_cell_style),
                Paragraph(str(node_count), table_cell_style),
                Paragraph(nodes_str, table_cell_style),
            ])
        tstyle = TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F0F4F8")]),
        ])
        elements.append(_make_table(tstyle, comp_rows))
        elements.append(Spacer(1, 16))

    # --- Edge Details (capped) ---
    if edge_data:
        elements.append(Paragraph("Edge Details", heading_style))
        edges = edge_data[:50]
        header = [Paragraph("#", table_header_style), Paragraph("Node A", table_header_style), Paragraph("Node B", table_header_style), Paragraph("Weight", table_header_style), Paragraph("Inlier Ratio", table_header_style)]
        edge_rows = [header]
        for i, edge in enumerate(edges):
            ratio = edge.get("inlier_ratio", "")
            if isinstance(ratio, float):
                ratio = str(round(ratio, 6))
            edge_rows.append([
                Paragraph(str(i), table_cell_style),
                Paragraph(str(edge.get("node_a", "")), table_cell_style),
                Paragraph(str(edge.get("node_b", "")), table_cell_style),
                Paragraph(str(edge.get("weight", 0)), table_cell_style),
                Paragraph(str(ratio) if ratio else "", table_cell_style),
            ])
        tstyle = TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F0F4F8")]),
        ])
        elements.append(_make_table(tstyle, edge_rows))
        if len(edge_data) > 50:
            elements.append(Paragraph(f"... and {len(edge_data) - 50} more edges (omitted for brevity)", sub_style))
        elements.append(Spacer(1, 16))

    # --- Selection Comparison with plot ---
    if selection_results:
        sel_names = selector_names or [f"Selector {i+1}" for i in range(len(selection_results))]
        elements.append(Paragraph("Subset Selection Comparison", heading_style))

        # Plot
        png_bytes = _plot_selection_comparison(selection_results, list(sel_names))
        img_reader = ImageReader(io.BytesIO(png_bytes))
        pw, ph = img_reader.getSize()
        max_w = 450.0
        scale = min(max_w / pw, 1.0) if pw > max_w else 1.0
        from reportlab.platypus import Image as RLImage
        elements.append(RLImage(io.BytesIO(png_bytes), width=pw * scale, height=ph * scale))

        # Summary table
        elements.append(Spacer(1, 8))
        header = [Paragraph("Selector", table_header_style), Paragraph("Selected", table_header_style), Paragraph("Coverage", table_header_style), Paragraph("New Edges", table_header_style)]
        sel_rows = [header]
        for name, result in zip(sel_names, selection_results):
            r = result.to_dict() if hasattr(result, "to_dict") else {k: v for k, v in vars(result).items()}
            count = r.get("selection_count", 0)
            cover = round(r.get("final_coverage_frac", 0), 6) if isinstance(r.get("final_coverage_frac"), float) else r.get("final_coverage_frac", "")
            edges_new = r.get("total_new_edges", 0)
            sel_rows.append([
                Paragraph(name, table_cell_style),
                Paragraph(str(count), table_cell_style),
                Paragraph(str(cover), table_cell_style),
                Paragraph(str(edges_new), table_cell_style),
            ])
        tstyle = TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F0F4F8")]),
        ])
        elements.append(_make_table(tstyle, sel_rows))
        elements.append(Spacer(1, 16))

    # --- Image Quality Scores with plot ---
    if quality_scores:
        elements.append(Paragraph("Image Quality Distribution", heading_style))
        png_bytes = _render_plot_to_bytes(lambda b: _plot_quality_distribution(quality_scores, b))
        img_reader = ImageReader(io.BytesIO(png_bytes))
        pw, ph = img_reader.getSize()
        max_w = 450.0
        scale = min(max_w / pw, 1.0) if pw > max_w else 1.0
        from reportlab.platypus import Image as RLImage
        elements.append(RLImage(io.BytesIO(png_bytes), width=pw * scale, height=ph * scale))

        elements.append(Spacer(1, 8))
        sample = quality_scores[0]
        if hasattr(sample, "to_dict"):
            fields = list(sample.to_dict().keys())
        else:
            fields = [k for k in vars(sample).keys() if not k.startswith("_")]

        header = [Paragraph(f.replace("_", " ").title(), table_header_style) for f in fields]
        qual_rows = [header]
        for sq in quality_scores[:100]:  # cap
            row_data = sq.to_dict() if hasattr(sq, "to_dict") else {k: v for k, v in vars(sq).items()}
            clean = []
            for f in fields:
                val = row_data.get(f, "")
                val_str = str(round(val, 6)) if isinstance(val, float) else str(val)
                clean.append(Paragraph(val_str, table_cell_style))
            qual_rows.append(clean)
        tstyle = TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F0F4F8")]),
        ])
        elements.append(_make_table(tstyle, qual_rows))
        if len(quality_scores) > 100:
            elements.append(Paragraph(f"... and {len(quality_scores) - 100} more images (omitted for brevity)", sub_style))
        elements.append(Spacer(1, 16))

    # --- Readiness Scores with plot ---
    if readiness_scores:
        elements.append(Paragraph("Readiness Scores", heading_style))
        png_bytes = _render_plot_to_bytes(lambda b: _plot_readiness_scores(readiness_scores, b))
        img_reader = ImageReader(io.BytesIO(png_bytes))
        pw, ph = img_reader.getSize()
        max_w = 450.0
        scale = min(max_w / pw, 1.0) if pw > max_w else 1.0
        from reportlab.platypus import Image as RLImage
        elements.append(RLImage(io.BytesIO(png_bytes), width=pw * scale, height=ph * scale))

        elements.append(Spacer(1, 8))
        sample = readiness_scores[0]
        if hasattr(sample, "to_dict"):
            fields = [k for k in sample.to_dict().keys() if not k.startswith("_")]
        else:
            fields = [k for k in vars(sample).keys() if not k.startswith("_")]

        header = [Paragraph(f.replace("_", " ").title(), table_header_style) for f in fields]
        ready_rows = [header]
        for entry in readiness_scores[:100]:  # cap
            row_data = entry.to_dict() if hasattr(entry, "to_dict") else {k: v for k, v in vars(entry).items()}
            clean = []
            for f in fields:
                val = row_data.get(f, "")
                val_str = str(round(val, 6)) if isinstance(val, float) else str(val)
                clean.append(Paragraph(val_str, table_cell_style))
            ready_rows.append(clean)
        tstyle = TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F0F4F8")]),
        ])
        elements.append(_make_table(tstyle, ready_rows))
        if len(readiness_scores) > 100:
            elements.append(Paragraph(f"... and {len(readiness_scores) - 100} more images (omitted for brevity)", sub_style))

    # Build the PDF
    doc.build(elements)
    return buf.getvalue()


def export_pdf_file(output_path: str, **kwargs: Any) -> str:
    """Write a PDF report directly to a file.

    Parameters
    ----------
    output_path : str
        Destination file path.
    **kwargs
        Passed to :func:`export_pdf`.

    Returns
    -------
    str
        Absolute path to the written file.
    """
    import os

    pdf_bytes = export_pdf(**kwargs)
    out = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    with open(out, "wb") as f:
        f.write(pdf_bytes)

    return out
