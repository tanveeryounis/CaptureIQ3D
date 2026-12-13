"""Greedy coverage selector for subset selection.

Iteratively picks the image that maximises *new* edge connections to the
already-selected set until ``max_subset_size`` is reached or no further
improvement is possible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .connectivity_graph import CoverageGraph


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class GreedySelectorParams:
    """Tuning parameters for greedy subset selection."""
    max_subset_size: int = 100
    min_component_nodes: int = 2
    greedy_coverage_thresh: float = 0.5       # stop if fraction of edges covered exceeds this
    epsilon_greedy: float = 0.1               # probability of random tie-break (0 → always greedy)


# ---------------------------------------------------------------------------
# GreedyCoverSelector
# ---------------------------------------------------------------------------

@dataclass
class SelectionResult:
    """Results from a subset-selection pass."""
    selected_images: list[str] = field(default_factory=list)
    selection_count: int = 0
    total_new_edges: int = 0
    final_coverage_frac: float = 0.0


class GreedyCoverSelector:
    """Greedy set-cover selector that maximises new edge connections."""

    def __init__(
        self,
        graph: CoverageGraph,
        candidates: Optional[list[str]] = None,
        params: Optional[GreedySelectorParams] = None,
    ) -> None:
        self.graph = graph
        self.candidates = candidates or []
        self.params = params or GreedySelectorParams()

    def select(
        self,
        seed_images: Optional[list[str]] = None,
        all_images: Optional[list[str]] = None,
    ) -> SelectionResult:
        """Run greedy selection.

        Parameters
        ----------
        seed_images : list[str] | None
            Initial pre-selected images.
        all_images : list[str] | None
            Pool of candidate images (default: use `self.candidates`).
        """
        selected: set[str] = set(seed_images or [])
        pool: list[str] = list(all_images or self.candidates)

        # Remove already-selected from pool
        for s in list(selected):
            if s in pool:
                pool.remove(s)

        result = SelectionResult(
            selected_images=list(selected),
            selection_count=len(selected),
        )

        # Compute initial coverage (only when seeds are provided)
        total_edges = len(self.graph._edge_weights)
        if total_edges > 0 and selected:
            covered_by_seed = self._count_covered_edges(selected)
            result.total_new_edges = covered_by_seed
            result.final_coverage_frac = covered_by_seed / total_edges

        for _ in range(self.params.max_subset_size):
            if not pool:
                break

            best_candidate: Optional[str] = None
            best_new_edges = -1

            for cand in pool:
                new_edges = self.graph.new_edge_coverage_from_path(cand, selected)
                # Apply epsilon-greedy randomisation to tied candidates
                if new_edges == best_new_edges and new_edges > 0:
                    import random
                    if random.random() < self.params.epsilon_greedy:
                        best_candidate = cand
                        best_new_edges = new_edges
                elif new_edges > best_new_edges:
                    best_candidate = cand
                    best_new_edges = new_edges

            # No candidate adds any edge — stop
            if best_new_edges <= 0 or best_candidate is None:
                break

            selected.add(best_candidate)
            pool.remove(best_candidate)
            result.selected_images = list(selected)
            result.selection_count = len(selected)

            # Compute actual distinct coverage from the current selected set
            covered_by_selected = self._count_covered_edges(selected)
            if total_edges > 0:
                result.total_new_edges = covered_by_selected
                result.final_coverage_frac = covered_by_selected / total_edges
                # Stop early if we've exceeded the coverage threshold and still have budget
                if result.final_coverage_frac >= self.params.greedy_coverage_thresh:
                    break
            else:
                result.total_new_edges = 0
                result.final_coverage_frac = 0.0

        return result

    def _count_covered_edges(self, selected_set: set[str]) -> int:
        """Count edges where *both* endpoints are in *selected_set*."""
        count = 0
        for (a, b) in self.graph._edge_weights:
            pa = self.graph.path_of(a)
            pb = self.graph.path_of(b)
            if pa and pb and pa in selected_set and pb in selected_set:
                count += 1
        return count


class RandomizedGreedySelector(GreedyCoverSelector):
    """Greedy selector with seed-controlled epsilon exploration.

    This is an explicit baseline for the product requirement: with epsilon=0
    it is identical to greedy selection; for epsilon>0 it occasionally selects
    a tied candidate using a reproducible random generator.
    """

    def __init__(
        self,
        graph: CoverageGraph,
        candidates: Optional[list[str]] = None,
        params: Optional[GreedySelectorParams] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(graph, candidates=candidates, params=params)
        self.seed = seed

    def select(
        self,
        seed_images: Optional[list[str]] = None,
        all_images: Optional[list[str]] = None,
    ) -> SelectionResult:
        import random

        if self.seed is None:
            return super().select(seed_images=seed_images, all_images=all_images)

        selected: set[str] = set(seed_images or [])
        pool: list[str] = list(all_images or self.candidates)
        for name in selected:
            if name in pool:
                pool.remove(name)
        rng = random.Random(self.seed)
        total_edges = len(self.graph._edge_weights)
        result = SelectionResult(selected_images=list(selected), selection_count=len(selected))

        for _ in range(self.params.max_subset_size):
            if not pool:
                break
            ranked = [(cand, self.graph.new_edge_coverage_from_path(cand, selected)) for cand in pool]
            best_value = max((value for _, value in ranked), default=-1)
            if best_value <= 0:
                break
            contenders = [cand for cand, value in ranked if value == best_value]
            if rng.random() < self.params.epsilon_greedy and len(contenders) > 1:
                candidate = rng.choice(contenders)
            else:
                candidate = sorted(contenders)[0]
            selected.add(candidate)
            pool.remove(candidate)
            covered = self._count_covered_edges(selected)
            result.selected_images = sorted(selected)
            result.selection_count = len(selected)
            result.total_new_edges = covered
            result.final_coverage_frac = covered / total_edges if total_edges else 0.0
            if result.final_coverage_frac >= self.params.greedy_coverage_thresh:
                break
        return result
