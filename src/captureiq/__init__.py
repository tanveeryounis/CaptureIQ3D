"""CaptureIQ3D — 3D reconstruction quality-aware image selection tool.

A local, CPU-only desktop-style web application that preflights an image
folder before photogrammetry: it measures image quality, verifies pairwise
feature matches, builds a coverage graph, and selects a compact, connected
subset for 3D reconstruction.

The application never uploads images or telemetry.
"""

__version__ = "0.1.0"
__author__ = "CaptureIQ3D Contributors"
__license__ = "MIT"
__url__ = "https://github.com/tanveeryounis/CaptureIQ3D"
