"""Quality-ranked selector for subset selection.

Ranks images by a quality score (e.g., exposure ratio, sharpness) and
selects the top-k, providing a *quality-only* baseline comparison against
graph-aware selectors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class QualitySelectorParams:
    """Tuning parameters for quality-based subset selection."""
    max_subset_size: int = 100


# ---------------------------------------------------------------------------
# ImageQualityScore
# ---------------------------------------------------------------------------

@dataclass
class ImageQualityScore:
    """Quality score for a single image."""
    image_path: str
    quality: float          # higher is better; 0–1 scale
    exposure_ratio: float = 0.0
    sharpness: float = 0.0


# ---------------------------------------------------------------------------
# QualityOnlySelector
# ---------------------------------------------------------------------------

@dataclass
class SelectionResult:
    """Results from a subset-selection pass."""
    selected_images: list[str] = field(default_factory=list)
    selection_count: int = 0


class QualityOnlySelector:
    """Rank images by quality score and select top-k."""

    def __init__(
        self,
        candidates: Optional[list[str]] = None,
        scores: Optional[dict[str, float]] = None,
        params: Optional[QualitySelectorParams] = None,
    ) -> None:
        """Parameters
        ----------
        candidates : list[str] | None
            Ordered image paths to rank.  Default order is used if no scores.
        scores : dict[str, float] | None
            Map of image_path → quality score.  If None all scores default to 0.0.
        params : QualitySelectorParams | None
        """
        self.candidates = candidates or []
        self.scores = scores or {}
        self.params = params or QualitySelectorParams()

    def compute_scores(
        self,
        quality_info: Optional[list[ImageQualityScore]] = None,
    ) -> dict[str, float]:
        """Compute quality scores from :class:`ImageQualityScore` objects.

        If *quality_info* is ``None``, returns the current score map unchanged.
        """
        if quality_info is None:
            return self.scores

        scores: dict[str, float] = {}
        for info in quality_info:
            # Composite: weighted average of components
            score = 0.4 * info.exposure_ratio + 0.3 * info.sharpness + 0.3 * info.quality
            scores[info.image_path] = score

        self.scores.update(scores)
        return self.scores

    def select(
        self,
        seed_images: Optional[list[str]] = None,
    ) -> SelectionResult:
        """Return top-k images by quality score.

        Parameters
        ----------
        seed_images : list[str] | None
            Initial pre-selected images (always included, regardless of score).
        """
        seed_set: set[str] = set(seed_images or [])
        pool: list[str] = [c for c in self.candidates if c not in seed_set]

        # Sort by quality descending; break ties by path name for stability
        ranked = sorted(pool, key=lambda p: (-self.scores.get(p, 0.0), p))

        k = max(0, self.params.max_subset_size - len(seed_set))
        selected_list = list(seed_set) + ranked[:k] if k > 0 else list(seed_set)

        return SelectionResult(
            selected_images=sorted(selected_list),
            selection_count=len(selected_list),
        )
