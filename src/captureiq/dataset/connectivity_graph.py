"""Coverage graph built from verified image-pair matches.

Wraps NetworkX graph operations over VerifiedMatch objects to expose
connected components, edge coverage maps, and per-image statistics useful
for subset selection in SfM/MVS pipelines.

NetworkX is imported lazily; all public methods degrade gracefully when
it is unavailable (returning ``None``-valued results with logged messages
suppressed for offline / no-dependency deployments).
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
# Result types
# ---------------------------------------------------------------------------

@dataclass
class VerifiedMatch:
    """Represents a verified image-pair match used for coverage graph construction."""
    img_a_path: str
    img_b_path: str
    n_inliers: int = 0
    inlier_ratio: float = 0.0


@dataclass
class CoverageGraphStats:
    """Summary statistics for the coverage graph."""
    n_images: int = 0
    n_edges: int = 0
    n_components: int = 0
    largest_component_size: int = 0
    max_inlier_count: int = 0
    min_inlier_count: int = 0
    mean_inlier_ratio: float = 0.0
    total_inliers: int = 0

    def to_dict(self) -> dict:
        return {
            "n_images": self.n_images,
            "n_edges": self.n_edges,
            "n_components": self.n_components,
            "largest_component_size": self.largest_component_size,
            "max_inlier_count": self.max_inlier_count,
            "min_inlier_count": self.min_inlier_count,
            "mean_inlier_ratio": round(self.mean_inlier_ratio, 6),
            "total_inliers": self.total_inliers,
        }


# ---------------------------------------------------------------------------
# CoverageGraph
# ---------------------------------------------------------------------------

class CoverageGraph:
    """Build and analyse an undirected coverage graph from verified matches.

    Parameters
    ----------
    min_inliers : int
        Only edges with ``n_inliers >= min_inliers`` are included as valid
        graph edges.
    """

    def __init__(self, min_inliers: int = 8) -> None:
        self.min_inliers = min_inliers
        self.graph: Optional[nx.Graph] = None  # type: ignore[annotation-unavailable]
        self._edge_weights: dict[tuple[int, int], int] = {}
        self._edge_ratios: dict[tuple[int, int], float] = {}
        self._node_paths: list[str] = []       # index → image path

    # -- construction -------------------------------------------------------

    def _ensure_graph(self) -> None:
        if self.graph is None or nx is None:  # type: ignore[attr-defined]
            self.graph = None
            return
        if not hasattr(self.graph, "nodes"):
            self.graph = nx.Graph()

    def add_image(self, image_path: str) -> int:
        """Register an image; returns its node index."""
        for i, p in enumerate(self._node_paths):
            if p == image_path:
                return i
        idx = len(self._node_paths)
        self._node_paths.append(image_path)
        if nx is not None:  # type: ignore[redundant-expr]
            self._ensure_graph()
            if self.graph is not None:
                self.graph.add_node(idx, path=image_path)  # type: ignore[attr-defined]
        return idx

    def add_edge(self, verified_match) -> None:
        """Add an edge from a *VerifiedMatch* if it meets ``min_inliers``."""
        n_inliers = getattr(verified_match, "n_inliers", 0)
        if n_inliers < self.min_inliers:
            return

        img_a = getattr(verified_match, "img_a_path", "")
        img_b = getattr(verified_match, "img_b_path", "")

        idx_a = self.add_image(img_a)
        idx_b = self.add_image(img_b)

        key = (min(idx_a, idx_b), max(idx_a, idx_b))

        if nx is not None and self.graph is not None:  # type: ignore[attr-defined]
            self._ensure_graph()
            if self.graph is not None:
                self.graph.add_edge(idx_a, idx_b, weight=n_inliers)  # type: ignore[attr-defined]

        self._edge_weights[key] = n_inliers
        ratio = getattr(verified_match, "inlier_ratio", 0.0)
        if ratio > 0:
            self._edge_ratios[key] = ratio

    def add_edges_from(self, verified_matches) -> None:
        """Convenience: add multiple VerifiedMatch objects."""
        for m in verified_matches:
            self.add_edge(m)

    # -- analysis -----------------------------------------------------------

    def get_stats(self) -> CoverageGraphStats:
        """Return summary statistics for the current graph."""
        if nx is None or self.graph is None:  # type: ignore[attr-defined]
            return CoverageGraphStats(n_images=len(self._node_paths))

        nodes = list(self.graph.nodes())
        edges = list(self.graph.edges(data=True))

        n_components = nx.number_connected_components(self.graph)  # type: ignore[name-defined]
        comps = list(nx.connected_components(self.graph))  # type: ignore[name-defined]
        largest = max(comps, key=len) if comps else set()

        inlier_values = [d.get("weight", 0) for _, _, d in edges]
        ratio_values = []
        for u, v, _ in edges:
            key = (min(u, v), max(u, v))
            if key in self._edge_ratios:
                ratio_values.append(self._edge_ratios[key])

        return CoverageGraphStats(
            n_images=len(nodes),
            n_edges=len(edges),
            n_components=n_components,
            largest_component_size=len(largest),
            max_inlier_count=max(inlier_values) if inlier_values else 0,
            min_inlier_count=min(inlier_values) if inlier_values else 0,
            mean_inlier_ratio=(sum(ratio_values) / len(ratio_values)) if ratio_values else 0.0,
            total_inliers=sum(inlier_values),
        )

    def get_connected_components(self) -> list[set[int]]:
        """Return list of connected component sets (by node index)."""
        if nx is None or self.graph is None:  # type: ignore[attr-defined]
            return []
        return [set(c) for c in nx.connected_components(self.graph)]  # type: ignore[name-defined]

    def get_component_of(self, image_path: str) -> Optional[set[int]]:
        """Return the connected component containing *image_path*, or ``None``."""
        idx = self.node_index(image_path)
        if idx is None:
            return None
        components = self.get_connected_components()
        for comp in components:
            if idx in comp:
                return comp
        return None

    def get_bridge_edges(self) -> list[tuple[int, int]]:
        """Return bridge edges (edges whose removal splits a component)."""
        if nx is None or self.graph is None:  # type: ignore[attr-defined]
            return []
        try:
            bridges = nx.bridges(self.graph)  # type: ignore[name-defined]
            return [(int(u), int(v)) for u, v in bridges]
        except Exception:
            return []

    def get_articulation_points(self) -> list[int]:
        """Return articulation points of the graph."""
        if nx is None or self.graph is None:  # type: ignore[attr-defined]
            return []
        try:
            pts = nx.articulation_points(self.graph)  # type: ignore[name-defined]
            return [int(n) for n in pts]
        except Exception:
            return []

    def is_image_covered(self, image_path: str) -> bool:
        """Check if an image is a node in the graph (i.e. has at least one edge)."""
        idx = self.node_index(image_path)
        if idx is None:
            return False
        if nx is not None and self.graph is not None:  # type: ignore[attr-defined]
            try:
                return self.graph.has_edge(idx, any(n for n in self.graph if n != idx))  # type: ignore[attr-defined]
            except Exception:
                return False
        # Fallback: check edge_weights for any key involving this index
        for (a, b) in self._edge_weights:
            if a == idx or b == idx:
                return True
        return False

    def new_edges_from(self, candidate_path: str, selected_set: set[str]) -> int:
        """Return number of *new* edges the candidate would add to *selected_set*.

        A candidate adds an edge to each already-selected image it is verified
        against.  This is a coverage proxy for greedy subset selection.
        """
        candidate_idx = self.node_index(candidate_path)
        if candidate_idx is None:
            return 0
        count = 0
        selected_indices = {self.node_index(p) for p in selected_set} - {None}
        for (a, b), weight in self._edge_weights.items():
            if a == candidate_idx and b in selected_indices:
                count += 1
            elif b == candidate_idx and a in selected_indices:
                count += 1
        return count

    def get_edge_coverage(self) -> dict[str, set[str]]:
        """Return adjacency map: image_path → set of neighbour paths."""
        adj: dict[str, set[str]] = {}
        for idx_a, path_a in enumerate(self._node_paths):
            if path_a not in adj:
                adj[path_a] = set()
        for (a, b) in self._edge_weights:
            pa = self.path_of(a)
            pb = self.path_of(b)
            if pa and pb:
                adj.setdefault(pa, set()).add(pb)
                adj.setdefault(pb, set()).add(pa)
        return adj

    def new_edge_coverage_from_path(self, candidate_path: str, selected_set: set[str]) -> int:
        """Count of new edge connections from *candidate_path* into *selected_set*."""
        candidate_idx = self.node_index(candidate_path)
        if candidate_idx is None:
            return 0
        selected_indices = {self.node_index(p) for p in selected_set} - {None}
        if not selected_indices:
            # First iteration: fall back to total degree (connectivity)
            count = 0
            for (a, b) in self._edge_weights:
                if a == candidate_idx or b == candidate_idx:
                    count += 1
            return count
        count = 0
        for (a, b) in self._edge_weights:
            if a == candidate_idx and b in selected_indices:
                count += 1
            elif b == candidate_idx and a in selected_indices:
                count += 1
        return count

    # -- helpers ------------------------------------------------------------

    def node_index(self, image_path: str) -> Optional[int]:
        """Return the node index for *image_path*, or ``None``."""
        for i, p in enumerate(self._node_paths):
            if p == image_path:
                return i
        return None

    def path_of(self, idx: int) -> Optional[str]:
        """Return the image path for node *idx*."""
        if 0 <= idx < len(self._node_paths):
            return self._node_paths[idx]
        return None

    def n_images(self) -> int:
        """Number of registered images."""
        return len(self._node_paths)

    def image_path(self, idx: int) -> Optional[str]:
        """Return the image path for node *idx*."""
        return self.path_of(idx)
