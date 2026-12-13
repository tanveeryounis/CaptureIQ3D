"""FastAPI app factory — wires routers to a SQLite-backed lifespan."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse

if TYPE_CHECKING:
    from captureiq.core.database import AnalysisDB


@asynccontextmanager
async def _sqlite_lifespan(app: FastAPI):
    """Yield a singleton AnalysisDB for the lifetime of the app."""
    from captureiq.core.database import AnalysisDB

    db_path = getattr(app.state, "_db_path", None)
    db = AnalysisDB(db_path=db_path)
    # Ensure SQLite schema is initialised before any request hits us.
    app.state.db = db  # type: ignore[attr-defined]
    # Per-app isolated job store (avoids test cross-contamination).
    app.state.analysis_jobs = {}  # type: ignore[attr-defined]
    yield
    # On shutdown, close the connection cleanly.
    try:
        db.close()
    except Exception:
        # SQLite cross-thread teardown is expected when TestClient
        # creates/destroys the lifespan in different threads during testing.
        pass


def create_app(db_path: Optional[str] = None) -> FastAPI:
    """Build and return the CaptureIQ3D FastAPI application.

    Args:
        db_path: Optional SQLite path. When None, defaults to "analysis.db"
            in the current working directory.
    """

    from captureiq import __version__
    from captureiq.api.routers import analysis_router, projects_router, results_router
    from fastapi import HTTPException

    # Pre-populate app.state before lifespan is attached so _sqlite_lifespan
    # can retrieve it via getattr(app.state, "_db_path", None).
    _app = FastAPI(
        title="CaptureIQ3D",
        description="3D reconstruction quality-aware image selection API",
        version=__version__,
        lifespan=_sqlite_lifespan,
    )

    # Pre-populate so _sqlite_lifespan can read it.
    # When db_path is None, AnalysisDB will use its own default.
    _app.state._db_path = db_path  # type: ignore[attr-defined]

    @_app.middleware("http")
    async def enforce_loopback(request, call_next):
        """Reject network clients even if the server is started with an unsafe host."""
        client_host = request.client.host if request.client is not None else ""
        if client_host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
            return JSONResponse(
                status_code=403,
                content={"detail": "CaptureIQ3D is restricted to loopback access"},
            )
        return await call_next(request)

    # Register routers (imported lazily to avoid circular imports).
    _app.include_router(projects_router)
    _app.include_router(analysis_router)
    _app.include_router(results_router)

    # Health-check endpoint — used by frontend to detect server availability.
    @_app.get("/api/status")
    def get_status() -> dict:
        return {
            "app": "CaptureIQ3D",
            "status": "running",
            "version": __version__,
            "local_only": True,
        }

    # Mount static frontend assets.
    from pathlib import Path
    from fastapi.staticfiles import StaticFiles

    _frontend_dir = Path(__file__).resolve().parent.parent / "frontend" / "web"
    if _frontend_dir.is_dir():
        _app.mount("/static", StaticFiles(directory=str(_frontend_dir / "static")), name="static")

    # Serve the frontend at the root path.
    from fastapi.responses import FileResponse

    @_app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index = _frontend_dir / "index.html"
        if index.is_file():
            return FileResponse(str(index))
        raise HTTPException(status_code=503, detail="Frontend not installed")

    return _app
