"""Connectivity graph construction from pairwise match results.

Builds a weighted undirected graph of image pairs where edges represent
geometrically verified feature matches (inliers).  Computes connected
components, bridge edges, and articulation points to flag weak or
critical connectivity in the candidate set.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

try:
    import networkx as nx
except ImportError:
    nx = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Graph metadata
# ---------------------------------------------------------------------------

@dataclass
class GraphStats:
    """Summary statistics for the constructed connectivity graph."""
    n_nodes: int = 0
    n_edges: int = 0
    n_components: int = 0
    largest_component_size: int = 0
    max_inlier_count: int = 0
    min_inlier_count: int = 0
    mean_inlier_ratio: float = 0.0
    total_inliers: int = 0

    def to_debug_string(self) -> str:
        lines = [
            f"n_nodes={self.n_nodes} n_edges={self.n_edges}",
            f"n_components={self.n_components}",
            f"largest_component={self.largest_component_size}",
            f"inlier_range=[{self.min_inlier_count}, {self.max_inlier_count}]",
            f"mean_inlier_ratio={self.mean_inlier_ratio:.4f}",
        ]
        return "\n".join(lines)


@dataclass
class ConnectivityFlags:
    """Structural flags derived from the graph topology."""
    has_isolated_nodes: bool = False
    isolated_node_indices: list[int] = field(default_factory=list)
    has_bridges: bool = False
    bridge_edges: list[tuple[int, int]] = field(default_factory=list)
    has_articulation_points: bool = False
    articulation_points: list[int] = field(default_factory=list)
    all_connected: bool = False

    def to_debug_string(self) -> str:
        lines = ["Connectivity flags:"]
        if self.isolated_node_indices:
            lines.append(f"  isolated_nodes={self.isolated_node_indices}")
        else:
            lines.append("  no isolated nodes")
        if self.bridge_edges:
            lines.append(f"  bridges={self.bridge_edges}")
        else:
            lines.append("  no bridge edges")
        if self.articulation_points:
            lines.append(f"  articulation_points={self.articulation_points}")
        else:
            lines.append("  no articulation points")
        lines.append(f"  all_connected={self.all_connected}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# ConnectivityGraphBuilder
# ---------------------------------------------------------------------------

class ConnectivityGraphBuilder:
    """Build and analyse a weighted connectivity graph from verified matches."""

    # -- construction ------------------------------------------------------

    def __init__(self, min_inlier_count: int = 8):
        """
        Args:
            min_inlier_count: Only edges with >= this many inliers are added.
        """
        self.min_inlier = min_inlier_count
        self.graph: Optional["nx.Graph"] = None  # type: ignore[assignment]
        self._edge_labels: dict[tuple[int, int], VerifiedEdgeLabel] = {}

    @classmethod
    def from_config(cls, config) -> "ConnectivityGraphBuilder":
        from captureiq.core.config import AppConfig
        cfg = config or AppConfig()
        return cls(min_inlier_count=cfg.matching.min_inlier_count)

    # -- adding edges ------------------------------------------------------

    def add_image(self, image_path: str, feature_info: dict) -> int:
        """Register an image.  Returns its node index."""
        if self.graph is None:
            self.graph = nx.Graph()  # type: ignore[union-attr]

        # Find next free node index
        existing = list(self.graph.nodes())  # type: ignore[attr-defined]
        candidate = max(existing, default=-1) + 1

        # Check if path already exists as a node
        for n in existing:
            if self.graph.nodes[n].get("path") == image_path:  # type: ignore[attr-defined]
                return int(n)

        self.graph.add_node(candidate, path=image_path, **feature_info)
        return candidate

    def add_edge(
        self,
        arg1,
        arg2=None,
        verified_match=None,
        overlap_proxy: float = 0.0,
    ):
        """Add (or update) an edge between *idx_a* and *idx_b*.

        Supports two call styles:
            add_edge(edge_label) — single VerifiedEdgeLabel/VerifiedMatch arg
            add_edge(idx_a, idx_b, verified_match, overlap_proxy=0.0) — positional

        Args:
            arg1: Node index (int) or VerifiedEdgeLabel/VerifiedMatch dataclass.
            arg2: When arg1 is an int, this is the second node index.
                  When arg1 is a dataclass, this is unused (None).
            verified_match: The VerifiedEdgeLabel or VerifiedMatch object.
            overlap_proxy: Estimated physical overlap [0, 1] (if known).
        """
        if self.graph is None:
            self.graph = nx.Graph()  # type: ignore[union-attr]

        # Dispatch based on call style
        if isinstance(arg1, (VerifiedEdgeLabel,)) or (
            hasattr(arg1, 'idx_a') and hasattr(arg1, 'idx_b')
        ):
            # Style 2: add_edge(edge_label) — single dataclass arg
            label = arg1
            idx_a, idx_b = label.idx_a, label.idx_b
            n_inliers = getattr(label, 'n_inliers', 0)
            inlier_ratio = getattr(label, 'inlier_ratio', 0.0)
            model_type = getattr(label, 'model_type', 'unknown')
            is_valid = getattr(label, 'is_valid', False)
            epipolar_error_mean = getattr(label, 'epipolar_error_mean', 0.0)
        else:
            # Style 1: add_edge(idx_a, idx_b, verified_match, overlap_proxy=0.0)
            idx_a = int(arg1)
            idx_b = int(arg2) if arg2 is not None else 0
            vm = verified_match
            n_inliers = getattr(vm, 'n_inliers', 0)
            inlier_ratio = getattr(vm, 'inlier_ratio', 0.0)
            model_type = getattr(vm, 'model_type', 'unknown')
            is_valid = getattr(vm, 'is_valid', False)
            epipolar_error_mean = getattr(vm, 'epipolar_error_mean', 0.0)

        weight = max(n_inliers, 1)
        self.graph.add_edge(idx_a, idx_b, weight=weight)  # type: ignore[attr-defined]

        label = VerifiedEdgeLabel(
            idx_a=idx_a,
            idx_b=idx_b,
            n_inliers=n_inliers,
            inlier_ratio=inlier_ratio,
            model_type=model_type,
            is_valid=is_valid,
            epipolar_error_mean=epipolar_error_mean,
            overlap_proxy=overlap_proxy,
        )
        edge_key = (min(idx_a, idx_b), max(idx_a, idx_b))
        self._edge_labels[edge_key] = label

    # -- analysis ----------------------------------------------------------

    def get_stats(self) -> GraphStats:
        """Compute and return summary statistics for the graph."""
        if self.graph is None or len(self.graph.nodes()) == 0:  # type: ignore[attr-defined]
            return GraphStats()

        nodes = list(self.graph.nodes())  # type: ignore[attr-defined]
        edges = list(self.graph.edges(data=True))  # type: ignore[attr-defined]

        n_components = nx.number_connected_components(self.graph)  # type: ignore[name-defined]
        components = list(nx.connected_components(self.graph))  # type: ignore[name-defined]
        largest = max(components, key=len) if components else set()

        inlier_values = []
        ratio_values = []
        for u, v, data in edges:
            w = data.get("weight", 0)
            inlier_values.append(w)
            label_key = (min(int(u), int(v)), max(int(u), int(v)))
            if label_key in self._edge_labels:
                ratio_values.append(self._edge_labels[label_key].inlier_ratio)

        return GraphStats(
            n_nodes=len(nodes),
            n_edges=len(edges),
            n_components=n_components,
            largest_component_size=len(largest),
            max_inlier_count=max(inlier_values) if inlier_values else 0,
            min_inlier_count=min(inlier_values) if inlier_values else 0,
            mean_inlier_ratio=sum(ratio_values) / len(ratio_values) if ratio_values else 0.0,
            total_inliers=sum(inlier_values),
        )

    def get_flags(self) -> ConnectivityFlags:
        """Compute structural flags (isolated nodes, bridges, articulation)."""
        flags = ConnectivityFlags()
        if self.graph is None or len(self.graph.nodes()) == 0:  # type: ignore[attr-defined]
            return flags

        # Isolated nodes
        iso = list(nx.isolates(self.graph))  # type: ignore[name-defined]
        flags.has_isolated_nodes = len(iso) > 0
        flags.isolated_node_indices = [int(n) for n in iso]

        # Connected components
        comps = list(nx.connected_components(self.graph))  # type: ignore[name-defined]
        flags.all_connected = len(comps) == 1

        # Bridges (edges whose removal increases number of connected components)
        try:
            bridges = list(nx.bridges(self.graph))  # type: ignore[name-defined]
            flags.has_bridges = len(bridges) > 0
            flags.bridge_edges = [
                (int(u), int(v)) for u, v in bridges
            ]
        except (nx.NetworkXPointlessConcept, AttributeError):  # type: ignore[attr-defined]
            flags.has_bridges = False
            flags.bridge_edges = []

        # Articulation points
        try:
            art_pts = list(nx.articulation_points(self.graph))  # type: ignore[name-defined]
            flags.has_articulation_points = len(art_pts) > 0
            flags.articulation_points = [int(n) for n in art_pts]
        except (nx.NetworkXPointlessConcept, AttributeError):  # type: ignore[attr-defined]
            flags.has_articulation_points = False
            flags.articulation_points = []

        return flags

    @staticmethod
    def build_graph(edges, n_nodes):
        """Build a graph from an explicit edge list and return stats.

        Creates *n_nodes* isolated nodes, adds each VerifiedEdgeLabel via
        ``add_edge()``, then returns :class:`GraphStats`.
        """
        builder = ConnectivityGraphBuilder()
        builder.graph = nx.Graph() if nx is not None else None  # type: ignore[assignment]
        builder._edge_labels = {}

        # Create isolated nodes so isolates/bridges/articulation detection works
        for i in range(n_nodes):
            if builder.graph is not None:  # type: ignore[attr-defined]
                builder.graph.add_node(i)  # type: ignore[attr-defined]

        for edge in edges:
            builder.add_edge(edge.idx_a, edge.idx_b, edge)

        return builder.get_stats()

    # -- reporting ---------------------------------------------------------

    def to_debug_string(self) -> str:
        if self.graph is None or len(self.graph.nodes()) == 0:  # type: ignore[attr-defined]
            return "Graph: (empty)"
        stats = self.get_stats()
        flags = self.get_flags()
        lines = [stats.to_debug_string(), flags.to_debug_string()]
        if self._edge_labels:
            lines.append("Edge details:")
            for k in sorted(self._edge_labels):
                v = self._edge_labels[k]
                icon = "V" if v.is_valid else "X"
                lines.append(
                    f"  [{icon}] {v.idx_a} - {v.idx_b}: "
                    f"inliers={v.n_inliers} ratio={v.inlier_ratio:.3f}"
                )
        return "\n".join(lines)

    def get_edge_labels(self) -> dict[tuple[int, int], VerifiedEdgeLabel]:
        return dict(self._edge_labels)


# ---------------------------------------------------------------------------
# Lightweight label (avoids import of VerifiedMatch in tests)
# ---------------------------------------------------------------------------

@dataclass
class VerifiedEdgeLabel:
    """Compact edge label carrying match statistics."""
    idx_a: int
    idx_b: int
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    model_type: str = "unknown"
    is_valid: bool = False
    epipolar_error_mean: float = 0.0
    overlap_proxy: float = 0.0
    mask_a_b64: str = ""

    def __hash__(self):
        a, b = min(self.idx_a, self.idx_b), max(self.idx_a, self.idx_b)
        return hash((a, b))
