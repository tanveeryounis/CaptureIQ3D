"""Package init — export FastAPI app factory."""

from captureiq.api.app import create_app

__all__ = ["create_app"]
