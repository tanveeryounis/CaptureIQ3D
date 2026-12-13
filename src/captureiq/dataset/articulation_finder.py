"""Articulation-point detection for coverage graphs.

Implements Tarjan's depth-first search algorithm to identify articulation
points (cut vertices) and bridge edges in undirected graphs built from
image-pair match data.  Useful for flagging *critical* images whose removal
would fragment the scene graph during subset selection.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class ArticulationReport:
    """Results from articulation-point analysis."""
    n_images: int = 0
    n_edges: int = 0
    n_articulation_points: int = 0
    n_bridges: int = 0
    articulation_point_indices: list[int] = field(default_factory=list)
    articulation_path_map: dict[int, str] = field(default_factory=dict)
    bridge_edges: list[tuple[int, int]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n_images": self.n_images,
            "n_edges": self.n_edges,
            "n_articulation_points": self.n_articulation_points,
            "n_bridges": self.n_bridges,
            "articulation_point_indices": self.articulation_point_indices,
            "bridge_edges": self.bridge_edges,
        }


# ---------------------------------------------------------------------------
# ArticulationPointFinder
# ---------------------------------------------------------------------------

class ArticulationPointFinder:
    """Identify articulation points and bridges in an undirected graph.

    Uses Tarjan's algorithm (iterative variant to avoid recursion limits).

    Parameters
    ----------
    adjacency : dict[int, set[int]]
        Adjacency map where keys are node indices and values are neighbour sets.
    """

    def __init__(self, adjacency: dict[int, set[int]]) -> None:
        self.adj = adjacency

    # -- public API ---------------------------------------------------------

    def find_articulation_points(self) -> list[int]:
        """Return list of articulation point indices."""
        disc: dict[int, int] = {}
        low: dict[int, int] = {}
        parent: dict[int, Optional[int]] = {}
        art_pts: set[int] = set()

        timer = [0]  # mutable cell

        def _dfs(u: int) -> None:
            stack: list[tuple[int, iter]] = [(u, iter(self.adj.get(u, set())))]
            disc[u] = low[u] = timer[0]
            timer[0] += 1
            parent[u] = None

            while stack:
                v, neighbours = stack[-1]
                try:
                    w = next(neighbours)
                except StopIteration:
                    stack.pop()
                    if stack:
                        parent_v = stack[-1][0]
                        low[parent_v] = min(low[parent_v], low[v])
                    if parent[v] is not None:
                        if low[v] > disc[parent[v]]:
                            art_pts.add(v)
                    return

                if w not in disc:
                    parent[w] = v
                    disc[w] = low[w] = timer[0]
                    timer[0] += 1
                    stack.append((w, iter(self.adj.get(w, set()))))
                elif w != parent[v]:
                    low[v] = min(low[v], disc[w])

        for start in self.adj:
            if start not in disc:
                _dfs(start)

        return sorted(art_pts)

    def find_bridges(self) -> list[tuple[int, int]]:
        """Return list of bridge edge pairs ``(u, v)`` with ``u < v``."""
        disc: dict[int, int] = {}
        low: dict[int, int] = {}
        parent: dict[int, Optional[int]] = {}
        bridges: list[tuple[int, int]] = []

        timer = [0]

        def _dfs(u: int) -> None:
            stack: list[tuple[int, iter]] = [(u, iter(self.adj.get(u, set())))]
            disc[u] = low[u] = timer[0]
            timer[0] += 1
            parent[u] = None

            while stack:
                v, neighbours = stack[-1]
                try:
                    w = next(neighbours)
                except StopIteration:
                    stack.pop()
                    if stack:
                        parent_v = stack[-1][0]
                        low[parent_v] = min(low[parent_v], low[v])
                    return

                if w not in disc:
                    parent[w] = v
                    disc[w] = low[w] = timer[0]
                    timer[0] += 1
                    stack.append((w, iter(self.adj.get(w, set()))))
                elif w != parent[v]:
                    low[v] = min(low[v], disc[w])

                if low[w] > disc[v]:
                    bridges.append((min(v, w), max(v, w)))

        for start in self.adj:
            if start not in disc:
                _dfs(start)

        return sorted(bridges)

    def run(self, path_map: Optional[dict[int, str]] = None) -> ArticulationReport:
        """Run full analysis and return a :class:`ArticulationReport`.

        Parameters
        ----------
        path_map : dict[int, str] | None
            Mapping from node index to image path.  If ``None`` the report
            contains only indices.
        """
        art_pts = self.find_articulation_points()
        bridges = self.find_bridges()

        n_edges = sum(len(neighs) for neighs in self.adj.values()) // 2

        ap_map: dict[int, str] = {}
        if path_map:
            ap_map = {idx: path_map[idx] for idx in art_pts if idx in path_map}

        return ArticulationReport(
            n_images=len(self.adj),
            n_edges=n_edges,
            n_articulation_points=len(art_pts),
            n_bridges=len(bridges),
            articulation_point_indices=art_pts,
            articulation_path_map=ap_map,
            bridge_edges=bridges,
        )
