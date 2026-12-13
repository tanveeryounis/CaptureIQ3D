"""Dataset connectivity analysis and subset selection algorithms.

M3 deliverables:
- CoverageGraph — build from verified matches, compute connected components
- ArticulationPointFinder — identify bridges / articulation points via Tarjan's
- ConnectedComponentPreserver — prevent unwanted fragmentation
- GreedyCoverSelector — max coverage with min images
- RandomBaselineSelector — random baseline for benchmark
- QualityOnlySelector — rank by quality, take top-k
- BenchmarkRunner — unified evaluation against all selectors
"""

from captureiq.dataset.connectivity_graph import CoverageGraph
from captureiq.dataset.articulation_finder import ArticulationPointFinder
from captureiq.dataset.component_preserver import ConnectedComponentPreserver
from captureiq.dataset.greedy_selector import GreedyCoverSelector
from captureiq.dataset.random_baseline import RandomBaselineSelector
from captureiq.dataset.quality_only import QualityOnlySelector
# BenchmarkRunner will be added back when benchmark.py is created (future milestone)
# from captureiq.dataset.benchmark import BenchmarkRunner

__all__ = [
    "CoverageGraph",
    "ArticulationPointFinder",
    "ConnectedComponentPreserver",
    "GreedyCoverSelector",
    "RandomBaselineSelector",
    "QualityOnlySelector",
]
