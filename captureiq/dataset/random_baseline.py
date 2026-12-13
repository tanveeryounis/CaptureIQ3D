"""Random baseline selector for subset selection benchmarks.

Provides a uniform-random sampling baseline against which smarter selectors
can be compared (e.g., greedy coverage, quality-ranked subsets).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RandomSelectorParams:
    """Tuning parameters for random baseline selection."""
    max_subset_size: int = 100
    seed: Optional[int] = None   # fix for reproducibility


# ---------------------------------------------------------------------------
# RandomBaselineSelector
# ---------------------------------------------------------------------------

@dataclass
class SelectionResult:
    """Results from a subset-selection pass."""
    selected_images: list[str] = field(default_factory=list)
    selection_count: int = 0


class RandomBaselineSelector:
    """Uniform-random image subset selector (baseline)."""

    def __init__(
        self,
        candidates: Optional[list[str]] = None,
        params: Optional[RandomSelectorParams] = None,
    ) -> None:
        self.candidates = candidates or []
        self.params = params or RandomSelectorParams()
        self._rng = random.Random(self.params.seed)

    def select(
        self,
        seed_images: Optional[list[str]] = None,
    ) -> SelectionResult:
        """Return a random subset of images.

        Parameters
        ----------
        seed_images : list[str] | None
            Initial pre-selected images (always included).
        """
        selected: set[str] = set(seed_images or [])
        pool: list[str] = [c for c in self.candidates if c not in selected]

        k = max(0, self.params.max_subset_size - len(selected))

        if k > 0 and pool:
            sample = self._rng.sample(pool, min(k, len(pool)))
            selected.update(sample)

        return SelectionResult(
            selected_images=list(selected),
            selection_count=len(selected),
        )
