"""Regression test: the shared AnalysisDB must work across server threads.

FastAPI runs synchronous endpoints in a threadpool while the application
lifespan creates the SQLite connection on the event-loop thread.  Before the
fix, every real uvicorn request failed with
``sqlite3.ProgrammingError: SQLite objects created in a thread can only be
used in that same thread``.  TestClient masked the bug, so this test exercises
the DB directly from a second thread.
"""

from __future__ import annotations

import threading

from captureiq.core.database import AnalysisDB


def test_db_connection_is_usable_from_another_thread(tmp_path):
    db = AnalysisDB(str(tmp_path / "threaded.db"))
    db.create_session("proj_thread", directory=str(tmp_path), status="imported")

    result = {}

    def query_from_worker() -> None:
        try:
            result["sessions"] = db.list_sessions()
            result["session"] = db.get_session("proj_thread")
        except Exception as exc:  # noqa: BLE001 - surfaced in the assertion
            result["error"] = exc

    worker = threading.Thread(target=query_from_worker)
    worker.start()
    worker.join(timeout=10)

    assert not worker.is_alive()
    assert "error" not in result, result.get("error")
    assert any(session.id == "proj_thread" for session in result["sessions"])
    assert result["session"] is not None
    assert result["session"].id == "proj_thread"
    db.close()
