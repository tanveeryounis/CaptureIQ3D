"""Ensure tests can import captureiq packages regardless of how pytest is invoked."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

# ---------------------------------------------------------------------------
# Fixtures for M2 image-quality tests
# ---------------------------------------------------------------------------

import pytest
from captureiq.backend.image_quality import ImageQualityAnalyzer


@pytest.fixture
def analyzer():
    """Return a default ImageQualityAnalyzer (no custom config)."""
    return ImageQualityAnalyzer()
