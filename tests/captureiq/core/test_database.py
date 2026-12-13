"""Tests for captureiq.core.database — Session, AnalysisDB, SessionManager."""

import os
import tempfile
import time

import pytest

from captureiq.core.database import AnalysisDB, Session, SessionManager


# ── Session dataclass ───────────────────────────────────────────────────────

class TestSession:
    def test_auto_id_on_empty(self):
        s = Session(name="test", project_dir="/tmp")
        assert len(s.id) == 12  # uuid hex[:12]
        assert isinstance(s.id, str)

    def test_no_duplicate_id_when_provided(self):
        provided_id = "customid123456"
        s = Session(id=provided_id, name="test")
        assert s.id == provided_id

    def test_auto_timestamp_on_empty(self):
        from datetime import datetime, timezone
        before = datetime.now(timezone.utc)
        s = Session(name="test", project_dir="/tmp")
        after = datetime.now(timezone.utc)
        ts = datetime.fromisoformat(s.created_at)
        assert before <= ts <= after

    def test_no_override_timestamp_when_provided(self):
        fixed_ts = "2023-11-14T22:13:20+00:00"
        s = Session(name="test", created_at=fixed_ts)
        assert s.created_at == fixed_ts

    def test_defaults(self):
        s = Session()
        assert s.id != ""  # auto-generated
        assert s.name == ""
        assert s.project_dir == ""
        assert s.detector_type == "SIFT"
        assert s.image_count == 0
        assert s.pair_count == 0
        assert s.selected_count == 0
        assert s.coverage_ratio == 0.0

    def test_custom_values(self):
        s = Session(
            id="abc123", name="my_session", project_dir="/data",
            detector_type="ORB", image_count=50, pair_count=200,
            selected_count=10, coverage_ratio=0.75,
        )
        assert s.id == "abc123"
        assert s.name == "my_session"
        assert s.detector_type == "ORB"
        assert s.image_count == 50


# ── AnalysisDB lifecycle & session CRUD ─────────────────────────────────────

class TestAnalysisDB:
    @pytest.fixture(autouse=True)
    def _tmpdb(self, tmp_path):
        self._tmpdir = tmp_path
        db_path = str(tmp_path / "test.db")
        self.db = AnalysisDB(db_path)
        yield
        self.db.close()

    # connect / close / connected
    def test_connected_false_initially(self):
        assert self.db.connected is False

    def test_connect_sets_state(self):
        conn = self.db.connect()
        assert self.db.connected is True
        assert conn is not None

    def test_close_resets_state(self):
        self.db.connect()
        self.db.close()
        assert self.db.connected is False

    def test_connect_twice_returns_same_conn(self):
        c1 = self.db.connect()
        c2 = self.db.connect()
        assert c1 is c2

    # create_session / get_session / update_session / list_sessions
    def test_create_and_get_session(self):
        sid = self.db.create_session(Session(name="s1", project_dir="/x"))
        retrieved = self.db.get_session(sid)
        assert retrieved is not None
        assert retrieved.id == sid
        assert retrieved.name == "s1"

    def test_get_nonexistent_session_returns_none(self):
        assert self.db.get_session("zzz_missing") is None

    def test_update_session(self):
        session = Session(name="original", project_dir="/x")
        self.db.create_session(session)
        session.name = "updated"
        session.image_count = 42
        self.db.update_session(session)
        retrieved = self.db.get_session(session.id)
        assert retrieved.name == "updated"
        assert retrieved.image_count == 42

    def test_list_sessions(self):
        s1 = Session(name="first", project_dir="/x")
        s2 = Session(name="second", project_dir="/x")
        self.db.create_session(s1)
        self.db.create_session(s2)
        sessions = self.db.list_sessions()
        assert len(sessions) == 2
        assert {s.id for s in sessions} == {s1.id, s2.id}

    def test_list_sessions_ordered_desc(self):
        s1 = Session(name="older", project_dir="/x", created_at="2023-01-01T00:00:00+00:00")
        self.db.create_session(s1)
        s2 = Session(name="newer", project_dir="/x", created_at="2024-01-01T00:00:00+00:00")
        self.db.create_session(s2)
        sessions = self.db.list_sessions()
        assert sessions[0].id == s2.id  # newest first


# ── AnalysisDB images & pairs ──────────────────────────────────────────────

class TestAnalysisDBRecords:
    @pytest.fixture(autouse=True)
    def _tmpdb(self, tmp_path):
        self._tmpdir = tmp_path
        db_path = str(tmp_path / "test.db")
        self.db = AnalysisDB(db_path)
        self.session_id = Session(name="test", project_dir="/x").id
        # create session row manually
        conn = self.db.connect()
        conn.execute(
            "INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?)",
            (self.session_id, "test", "/x", time.time(),
             "SIFT", 0, 0, 0, 0.0),
        )
        conn.commit()
        yield
        self.db.close()

    def test_insert_images(self):
        images = [
            (self.session_id, "a.jpg", "/x/a.jpg", 1920, 1080, "JPEG", 50000, None, None, None, None, 100, None, time.time()),
        ]
        self.db.insert_images(images)
        rows = self.db.get_session_images(self.session_id)
        assert len(rows) == 1

    def test_insert_pairs(self):
        pairs = [
            (self.session_id, "a.jpg", "b.jpg", 50, 30, 1, 0.85, time.time()),
        ]
        self.db.insert_pairs(pairs)
        rows = self.db.get_session_pairs(self.session_id)
        assert len(rows) == 1

    def test_insert_selection(self):
        self.db.insert_selection(self.session_id, "a.jpg", "greedy", 0.5)
        filenames = self.db.get_session_selection(self.session_id)
        assert filenames == ["a.jpg"]

    def test_insert_selection_duplicate_ignored(self):
        self.db.insert_selection(self.session_id, "a.jpg", "greedy", 0.5)
        self.db.insert_selection(self.session_id, "a.jpg", "quality", 0.7)
        filenames = self.db.get_session_selection(self.session_id)
        assert filenames == ["a.jpg"]

    def test_get_session_images_empty(self):
        assert self.db.get_session_images(self.session_id) == []

    def test_get_session_pairs_empty(self):
        assert self.db.get_session_pairs(self.session_id) == []


# ── SessionManager lifecycle ────────────────────────────────────────────────

class TestSessionManager:
    @pytest.fixture(autouse=True)
    def _tmpdir(self, tmp_path):
        db_path = str(tmp_path / "sm.db")
        self.sm = SessionManager(db_path)
        yield
        self.sm.close()

    def test_create_session(self):
        session = self.sm.create("test", "/x")
        assert session.name == "test"
        assert session.project_dir == "/x"
        assert session.detector_type == "SIFT"
        assert self.sm.current_session.id == session.id

    def test_create_sets_current(self):
        s = self.sm.create("s1", "/x")
        assert self.sm.current_session is s

    def test_load_existing_session(self):
        before_id = self.sm.create("loaded", "/x").id
        loaded = self.sm.load(before_id)
        assert loaded is not None
        assert loaded.id == before_id
        # current should now point to loaded session
        assert self.sm.current_session.id == before_id

    def test_load_nonexistent_returns_none(self):
        assert self.sm.load("zzz_missing") is None

    def test_create_then_close(self):
        s = self.sm.create("temp", "/x")
        self.sm.close()
        assert not self.sm.connected

    def test_db_property(self):
        assert self.sm.db is not None
        assert self.sm.db.connected is False  # never connected via SessionManager yet


# ── Edge cases ──────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_session_auto_id_uniqueness(self):
        s1 = Session()
        s2 = Session()
        assert s1.id != s2.id

    def test_analysisdb_temp_dir_creation(self, tmp_path):
        nested = str(tmp_path / "a" / "b" / "sub.db")
        db = AnalysisDB(nested)
        db.connect()
        assert os.path.exists(nested)
        db.close()

    def test_session_manager_db_accessible(self):
        sm = SessionManager("/tmp/sms_test.db")
        db_ref = sm.db
        assert db_ref is not None
        sm.close()
