"""Connected-component preservation for subset selection.

Ensures that any selected subset of images keeps every connected component
with >= ``min_component_nodes`` intact, preventing unwanted fragmentation of
the scene graph during greedy or random coverage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ComponentPreserverConfig:
    """Parameters controlling component preservation."""
    min_component_nodes: int = 2   # keep component if >= this many nodes
    enforce_global_max: bool = True  # still honour the global max-subset-size


# ---------------------------------------------------------------------------
# ConnectedComponentPreserver
# ---------------------------------------------------------------------------

class ConnectedComponentPreserver:
    """Keep connected components from being partially removed.

    During subset selection, when an image is selected it also "pulls in" every
    other node of its connected component (provided the component has >=
    ``min_component_nodes`` nodes).  This prevents accidental fragmentation.
    """

    def __init__(
        self,
        components: list[set[int]],
        path_map: dict[int, str],
        config: Optional[ComponentPreserverConfig] = None,
    ) -> None:
        self.components = components
        self.path_map = path_map  # idx → path
        self.config = config or ComponentPreserverConfig()

        # Build fast lookup: node index → component index
        self._node_to_comp: dict[int, int] = {}
        for ci, comp in enumerate(components):
            for node in comp:
                self._node_to_comp[node] = ci

    def get_component_nodes(self, image_path: str) -> Optional[set[str]]:
        """Return all image paths in the same component as *image_path*."""
        idx = self._index_of(image_path)
        if idx is None:
            return None
        ci = self._node_to_comp.get(idx)
        if ci is None or ci >= len(self.components):
            return None
        comp = self.components[ci]
        return {self.path_map[n] for n in comp if n in self.path_map}

    def get_small_component_nodes(self, image_path: str) -> set[str]:
        """Return nodes of the *small* component that would form if this image
        is removed.  Used to decide whether to keep the entire component."""
        idx = self._index_of(image_path)
        if idx is None:
            return set()
        ci = self._node_to_comp.get(idx)
        if ci is None or ci >= len(self.components):
            return set()

        comp = self.components[ci]
        # If component itself is already tiny, all its nodes are "small"
        if len(comp) < self.config.min_component_nodes:
            return {self.path_map[n] for n in comp if n in self.path_map}
        return set()

    def should_keep_component(self, image_path: str) -> bool:
        """Return True if removing *image_path* would violate the minimum size."""
        idx = self._index_of(image_path)
        if idx is None:
            return False
        ci = self._node_to_comp.get(idx)
        if ci is None or ci >= len(self.components):
            return False
        return len(self.components[ci]) < self.config.min_component_nodes

    def preserve_component(
        self, selected: set[str], candidate_path: str
    ) -> set[str]:
        """Given a *selected* set and a newly-added *candidate*, also add every
        node of the candidate's component (if small)."""
        comp_paths = self.get_small_component_nodes(candidate_path)
        if not comp_paths:
            return selected
        return selected | comp_paths

    def _index_of(self, image_path: str) -> Optional[int]:
        """Find the internal node index for *image_path*."""
        # path_map is idx → path; invert it here.
        for idx, p in self.path_map.items():
            if p == image_path:
                return idx
        return None

    def split_component(
        self, selected: set[str], candidate_path: str
    ) -> Optional[set[str]]:
        """If adding *candidate* to *selected* would fragment a large component,
        suggest the minimal add-on to keep it intact (returns ``None`` when no
        risk)."""
        idx = self._index_of(candidate_path)
        if idx is None:
            return None
        ci = self._node_to_comp.get(idx)
        if ci is None or ci >= len(self.components):
            return None

        comp = self.components[ci]
        # Only flag risk for large components that could be split
        if len(comp) < self.config.min_component_nodes:
            return None

        remaining = comp - {n for n in self.path_map if self.path_map[n] in selected | {candidate_path}}
        if remaining and len(remaining) < len(comp):
            # Some nodes already reachable, but not all — potential split
            suggested = {self.path_map[n] for n in remaining}
            return suggested
        return None
