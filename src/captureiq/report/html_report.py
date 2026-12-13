"""HTML report generation for CaptureIQ3D analysis results.

Produces a self-contained HTML report with:
- Coverage graph statistics table
- Embedded matplotlib visualisations (rendered to PNG, embedded as base64)
- Subset selection comparison chart
- Image quality distribution plot
- Readiness score summary

All plots use the ``Agg`` backend so no display server is needed (CPU-only).
"""

from __future__ import annotations

import io
import uuid
import base64
import html
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence


def _escape(value: Any) -> str:
    """Escape dynamic values before inserting them into HTML content."""
    return html.escape(str(value), quote=True)


def _render_plot_to_base64(plot_func) -> str:
    """Execute a matplotlib plotting function and return the figure as base64 PNG.

    Parameters
    ----------
    plot_func : callable
        A zero-argument callable that draws on pyplot and saves to an BytesIO buffer.

    Returns
    -------
    str
        ``data:image/png;base64,<encoded>`` URI string.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    plot_func(buf)
    buf.seek(0)
    png_bytes = buf.getvalue()
    buf.close()
    return f"data:image/png;base64,{base64.b64encode(png_bytes).decode('utf-8')}"


# ---------------------------------------------------------------------------
# Plot generators — each produces a figure on the given buffer
# ---------------------------------------------------------------------------

def _plot_coverage_summary(stats: Any, buf: io.BytesIO) -> None:
    """Bar chart of coverage graph statistics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = stats.to_dict() if hasattr(stats, "to_dict") else dict(stats)

    labels = []
    values = []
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


def _plot_selection_comparison(results: Sequence[Any], names: List[str]) -> str:
    """Comparison chart of subset selection results → base64 PNG URI."""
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
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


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

    labels = []
    values = []
    for s in scores:
        if hasattr(s, "to_dict"):
            d = s.to_dict()
        else:
            d = {k: v for k, v in vars(s).items()}
        val = d.get("overall_score", d.get("score", None))
        if val is not None:
            # Use path basename for label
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
# HTML template helpers
# ---------------------------------------------------------------------------

_HEADER = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 2rem; color: #333; background: #fafafa; }}
h1 {{ color: #1a1a2e; border-bottom: 2px solid #4C72B0; padding-bottom: 0.5rem; }}
h2 {{ color: #4C72B0; margin-top: 2rem; }}
table {{ border-collapse: collapse; width: 100%; max-width: 800px; margin: 1rem 0; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
th {{ background: #4C72B0; color: white; }}
tr:nth-child(even) {{ background: #f5f5f5; }}
img.plot {{ max-width: 95%; height: auto; margin: 1rem 0; border-radius: 4px; box-shadow: 0 1px 3px rgba(0,0,0,0.15); }}
.meta {{ color: #666; font-size: 0.9rem; margin-bottom: 1.5rem; }}
.section {{ background: white; padding: 1.5rem; border-radius: 6px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 1.5rem; }}
</style>
</head>
<body>
"""

_FOOTER = """\
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def export_html(
    graph_stats: Optional[Any] = None,
    component_data: Optional[List[Dict[str, Any]]] = None,
    edge_data: Optional[List[Dict[str, Any]]] = None,
    selection_results: Optional[Sequence[Any]] = None,
    selector_names: Optional[List[str]] = None,
    quality_scores: Optional[Sequence[Any]] = None,
    readiness_scores: Optional[Sequence[Any]] = None,
    project_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate a self-contained HTML report.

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
    str
        Complete HTML document as a string.
    """
    title = f"CaptureIQ3D Report{f' — {_escape(project_id)}' if project_id else ''}"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    parts: List[str] = [_HEADER.format(title=title)]
    parts.append(f'<h1>{title}</h1>')
    parts.append(f'<div class="meta">Generated: {now}</div>')

    # --- Coverage Graph Stats ---
    if graph_stats is not None:
        data = graph_stats.to_dict() if hasattr(graph_stats, "to_dict") else {k: v for k, v in vars(graph_stats).items()}
        plot_uri = _render_plot_to_base64(lambda b: _plot_coverage_summary(graph_stats, b))

        parts.append('<div class="section"><h2>Coverage Graph Statistics</h2>')
        parts.append(f'<img class="plot" src="{plot_uri}" alt="Coverage summary plot">')
        parts.append('<table><tr><th>Metric</th><th>Value</th></tr>')
        for k, v in data.items():
            if isinstance(v, float):
                v = round(v, 6)
            elif isinstance(v, bool):
                v = str(v)
            parts.append(f"<tr><td>{_escape(k)}</td><td>{_escape(v)}</td></tr>")
        parts.append("</table></div>")

    # --- Connected Components ---
    if component_data:
        parts.append('<div class="section"><h2>Connected Components</h2>')
        parts.append('<table><tr><th>#</th><th>Node Count</th><th>Nodes</th></tr>')
        for i, comp in enumerate(component_data):
            nodes_str = "; ".join(_escape(n) for n in sorted(comp.get("nodes", []), key=str))
            parts.append(f"<tr><td>{i+1}</td><td>{_escape(comp.get('node_count', len(comp.get('nodes', []))))}</td><td>{nodes_str}</td></tr>")
        parts.append("</table></div>")

    # --- Edge Details (capped for readability) ---
    if edge_data:
        edges = edge_data[:100]  # cap display
        parts.append(f'<div class="section"><h2>Edge Details ({len(edge_data)} total, showing first {min(len(edges), 100)})</h2>')
        parts.append('<table><tr><th>#</th><th>Node A</th><th>Node B</th><th>Weight</th><th>Inlier Ratio</th></tr>')
        for i, edge in enumerate(edges):
            ratio = edge.get("inlier_ratio", "")
            if isinstance(ratio, float):
                ratio = round(ratio, 6)
            parts.append(f"<tr><td>{i}</td><td>{_escape(edge.get('node_a', ''))}</td><td>{_escape(edge.get('node_b', ''))}</td>"
                         f"<td>{_escape(edge.get('weight', 0))}</td><td>{_escape(ratio)}</td></tr>")
        parts.append("</table></div>")

    # --- Selection Comparison ---
    if selection_results:
        sel_names = selector_names or [f"Selector {i+1}" for i in range(len(selection_results))]
        plot_uri = _render_plot_to_base64(
            lambda b, r=selection_results, n=list(sel_names): _plot_selection_comparison(r, n)
        )
        parts.append('<div class="section"><h2>Subset Selection Comparison</h2>')
        parts.append(f'<img class="plot" src="{plot_uri}" alt="Selection comparison plot">')

        # Summary table
        parts.append('<table><tr><th>Selector</th><th>Selected</th><th>Coverage</th><th>New Edges</th></tr>')
        for name, result in zip(sel_names, selection_results):
            r = result.to_dict() if hasattr(result, "to_dict") else {k: v for k, v in vars(result).items()}
            count = r.get("selection_count", 0)
            cover = round(r.get("final_coverage_frac", 0), 6) if isinstance(r.get("final_coverage_frac"), float) else r.get("final_coverage_frac", "")
            edges_new = r.get("total_new_edges", 0)
            parts.append(f"<tr><td>{_escape(name)}</td><td>{_escape(count)}</td><td>{_escape(cover)}</td><td>{_escape(edges_new)}</td></tr>")
        parts.append("</table></div>")

    # --- Image Quality Scores ---
    if quality_scores:
        plot_uri = _render_plot_to_base64(
            lambda b, s=quality_scores: _plot_quality_distribution(s, b)
        )
        parts.append('<div class="section"><h2>Image Quality Distribution</h2>')
        parts.append(f'<img class="plot" src="{plot_uri}" alt="Quality distribution plot">')
        parts.append("<p>Total images scored: <strong>" + str(len(quality_scores)) + "</strong></p>")

        # Per-image detail table (capped)
        if quality_scores:
            sample = quality_scores[0]
            if hasattr(sample, "to_dict"):
                fields = list(sample.to_dict().keys())
            else:
                fields = [k for k in vars(sample).keys() if not k.startswith("_")]
            parts.append(f'<table><tr><th>{"</th><th>".join(_escape(field) for field in fields)}</th></tr>')
            for sq in quality_scores[:100]:  # cap
                row_data = sq.to_dict() if hasattr(sq, "to_dict") else {k: v for k, v in vars(sq).items()}
                clean = []
                for f in fields:
                    val = row_data.get(f, "")
                    if isinstance(val, float):
                        val = round(val, 6)
                    clean.append(_escape(val))
                parts.append(f"<tr><td>{'</td><td>'.join(clean)}</td></tr>")
            parts.append("</table></div>")

    # --- Readiness Scores ---
    if readiness_scores:
        plot_uri = _render_plot_to_base64(
            lambda b, s=readiness_scores: _plot_readiness_scores(s, b)
        )
        parts.append('<div class="section"><h2>Readiness Scores</h2>')
        parts.append(f'<img class="plot" src="{plot_uri}" alt="Readiness scores plot">')

        sample = readiness_scores[0]
        if hasattr(sample, "to_dict"):
            fields = [k for k in sample.to_dict().keys() if not k.startswith("_")]
        else:
            fields = [k for k in vars(sample).keys() if not k.startswith("_")]
        parts.append(f'<table><tr><th>{"</th><th>".join(_escape(field) for field in fields)}</th></tr>')
        for entry in readiness_scores[:100]:
            row_data = entry.to_dict() if hasattr(entry, "to_dict") else {k: v for k, v in vars(entry).items()}
            clean = []
            for f in fields:
                val = row_data.get(f, "")
                if isinstance(val, float):
                    val = round(val, 6)
                clean.append(_escape(val))
            parts.append(f"<tr><td>{'</td><td>'.join(clean)}</td></tr>")
        parts.append("</table></div>")

    # --- Export Metadata ---
    report_meta = {"generated_at": now}
    if project_id:
        report_meta["project_id"] = project_id
    if metadata:
        for k, v in metadata.items():
            if isinstance(v, (list, dict)):
                report_meta[k] = str(v)
            else:
                report_meta[k] = v

    parts.append('<div class="section"><h2>Report Metadata</h2>')
    parts.append('<table><tr><th>Field</th><th>Value</th></tr>')
    for k, v in report_meta.items():
        parts.append(f"<tr><td>{_escape(k)}</td><td>{_escape(v)}</td></tr>")
    parts.append("</table></div>")

    parts.append(_FOOTER)

    return "\n".join(parts)


def export_html_file(
    output_path: str,
    **kwargs: Any,
) -> str:
    """Write an HTML report directly to a file.

    Parameters
    ----------
    output_path : str
        Destination file path.
    **kwargs
        Passed to :func:`export_html`.

    Returns
    -------
    str
        Absolute path to the written file.
    """
    import os

    html_content = export_html(**kwargs)
    out = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    with open(out, "w", encoding="utf-8") as f:
        f.write(html_content)

    return out
