"""SQLite persistence for analysis sessions and results."""

from __future__ import annotations

import os
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional, Sequence


def _now_utc_iso() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Session:
    """Represents a single analysis session (projects.py router view)."""

    id: str = ""
    name: str = ""
    directory: str = ""
    status: str = "imported"
    created_at: str = ""
    updated_at: str = ""
    image_count: int = 0
    quality_scores_path: Optional[str] = None
    connectivity_path: Optional[str] = None
    selection_path: Optional[str] = None
    export_paths: List[str] = field(default_factory=list)

    # Legacy aliases (old schema fields) for backward compat
    project_dir: str = ""
    detector_type: str = "SIFT"
    pair_count: int = 0
    selected_count: int = 0
    coverage_ratio: float = 0.0

    def __post_init__(self):
        if not self.id:
            self.id = uuid.uuid4().hex[:12]
        # Auto-populate ISO-8601 timestamps when not supplied.
        if not self.created_at:
            self.created_at = _now_utc_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        # Keep legacy aliases in sync when set
        if self.directory and not self.project_dir:
            self.project_dir = self.directory
        if self.project_dir and not self.directory:
            self.directory = self.project_dir


class AnalysisDB:
    """SQLite-backed storage for CaptureIQ3D analysis data."""

    SCHEMA = """
        CREATE TABLE IF NOT EXISTS sessions (
            id   TEXT PRIMARY KEY,
            name TEXT NOT NULL DEFAULT '',
            directory TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'imported',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            image_count INTEGER NOT NULL DEFAULT 0,
            detector_type TEXT NOT NULL DEFAULT 'SIFT',
            pair_count INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS images (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT NOT NULL REFERENCES sessions(id),
            filename    TEXT NOT NULL,
            full_path   TEXT NOT NULL,
            width       INTEGER,
            height      INTEGER,
            format      TEXT,
            file_size   INTEGER,
            exif_gps_lat REAL,
            exif_gps_lon REAL,
            focal_length_mm REAL,
            orientation_deg REAL,
            feature_count INTEGER DEFAULT 0,
            descriptor_file TEXT,
            scanned_at  REAL
        );

        CREATE TABLE IF NOT EXISTS image_pairs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT NOT NULL REFERENCES sessions(id),
            image_a     TEXT NOT NULL,
            image_b     TEXT NOT NULL,
            match_count INTEGER DEFAULT 0,
            inlier_count INTEGER DEFAULT 0,
            valid_edge   INTEGER DEFAULT 0,
            similarity_score REAL,
            computed_at  REAL
        );

        CREATE TABLE IF NOT EXISTS selected_subset (
            session_id  TEXT NOT NULL REFERENCES sessions(id),
            filename    TEXT NOT NULL,
            added_for   TEXT DEFAULT '',
            coverage_contribution REAL DEFAULT 0.0,
            PRIMARY KEY (session_id, filename)
        );
        CREATE TABLE IF NOT EXISTS analysis_checkpoints (
            session_id TEXT PRIMARY KEY REFERENCES sessions(id),
            stage TEXT NOT NULL,
            progress REAL NOT NULL DEFAULT 0,
            message TEXT NOT NULL DEFAULT '',
            payload TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL
        );
    """

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            db_path = "analysis.db"
        self.db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None

    @property
    def connected(self) -> bool:
        return self._conn is not None

    def connect(self) -> sqlite3.Connection:
        """Open database connection and ensure schema exists."""
        if self.connected:
            return self._conn
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        # FastAPI executes synchronous endpoints in a worker thread while the
        # lifespan (which creates this connection) runs on the event-loop
        # thread.  The connection must therefore be shareable across threads.
        # SQLite is compiled in serialized mode in CPython builds, and WAL +
        # a busy timeout keep concurrent local requests safe.  CaptureIQ3D is
        # a single-user local application, so a connection pool is unnecessary.
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(self.SCHEMA)
        # Ensure pair_count column exists (migration for pre-existing DBs).
        self._conn.execute("PRAGMA journal_mode=WAL")
        cursor = self._conn.execute("PRAGMA table_info(sessions)")
        columns = [row[1] for row in cursor.fetchall()]
        if "pair_count" not in columns:
            self._conn.execute("ALTER TABLE sessions ADD COLUMN pair_count INTEGER DEFAULT 0")
        return self._conn

    def close(self) -> None:
        """Close database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def create_session(
        self,
        project_id: "Session | str",
        directory: Optional[str] = None,
        status: str = "imported",
        image_count: int = 0,
        created_at: Optional[str] = None,
        updated_at: Optional[str] = None,
        detector_type: str = "SIFT",
    ) -> str:
        """Insert a new session and return its id.

        Accepts either a Session dataclass as first arg (extracting id/directory/status/etc.)
        or positional keyword args for backward compatibility with existing callers in projects.py.
        """
        # Handle Session-object overload
        sess: Optional[Session] = None
        if isinstance(project_id, Session):
            sess = project_id
            effective_id = sess.id or uuid.uuid4().hex[:12]
            eff_directory = sess.directory or sess.project_dir or ""
            eff_status = sess.status or "imported"
            eff_image_count = getattr(sess, "image_count", 0) or image_count
            eff_detector = getattr(sess, "detector_type", None) or detector_type
            project_id = effective_id
            directory = eff_directory
            status = eff_status
            image_count = eff_image_count
            detector_type = eff_detector
            # Preserve timestamps supplied on the dataclass.
            if not created_at and sess.created_at:
                created_at = sess.created_at
            if not updated_at and sess.updated_at:
                updated_at = sess.updated_at

        conn = self.connect()
        now = created_at or datetime.now(timezone.utc).isoformat()
        updated = updated_at or now
        name = ""
        # Use the session name when a Session object was supplied.
        if sess is not None and getattr(sess, "name", None):
            name = sess.name
        elif directory:
            # Derive a display name from the directory basename
            import os as _os
            name = _os.path.basename(os.path.normpath(directory))

        conn.execute(
            "INSERT OR REPLACE INTO sessions (id, name, directory, status, created_at, updated_at, image_count, detector_type, pair_count) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (project_id, name, directory, status, now, updated, image_count, detector_type, 0),
        )
        conn.commit()
        return project_id

    def update_session(self, session_id_or_session: "Session | str", **kwargs) -> None:
        """Update existing session metadata by keyword args.

        Accepts either a session_id string or a Session dataclass (fields
        are extracted and used as kwargs; the dataclass id is used for WHERE).
        """
        if isinstance(session_id_or_session, Session):
            sess = session_id_or_session
            session_id = sess.id
            # Merge any explicitly passed kwargs over dataclass fields.
            for attr in ("name", "status", "image_count", "detector_type", "pair_count"):
                val = getattr(sess, attr, None)
                if val is not None and attr not in kwargs:
                    kwargs[attr] = val
        else:
            session_id = session_id_or_session
        """Update existing session metadata by keyword args."""
        conn = self.connect()
        updates = []
        values = []
        if "name" in kwargs:
            updates.append("name=?")
            values.append(kwargs["name"])
        if "status" in kwargs:
            updates.append("status=?")
            values.append(kwargs["status"])
        if "directory" in kwargs:
            updates.append("directory=?")
            values.append(kwargs["directory"])
        if "image_count" in kwargs:
            updates.append("image_count=?")
            values.append(kwargs["image_count"])
        if "detector_type" in kwargs:
            updates.append("detector_type=?")
            values.append(kwargs["detector_type"])
        if "pair_count" in kwargs:
            updates.append("pair_count=?")
            values.append(kwargs["pair_count"])
        if "updated_at" in kwargs:
            updates.append("updated_at=?")
            values.append(kwargs["updated_at"])
        if updates:
            # Always refresh updated_at unless caller explicitly set it.
            has_updated = "updated_at" in kwargs
            if not has_updated:
                updates.append("updated_at=?")
                values.append(_now_utc_iso())
            conn.execute(
                f"UPDATE sessions SET {', '.join(updates)} WHERE id=?",
                values + [session_id],
            )
            conn.commit()

    def get_session(self, session_id: str) -> Optional[Session]:
        """Retrieve a session by id."""
        conn = self.connect()
        row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            return None
        return Session(
            id=row[0],
            name=row[1],
            directory=row[2],
            status=row[3],
            created_at=row[4],
            updated_at=row[5],
            image_count=row[6] or 0,
            detector_type=row[7] or "SIFT",
            pair_count=row[8] if len(row) > 8 and row[8] is not None else 0,
        )

    def get_project(self, directory: str) -> Optional[Session]:
        """Find a session whose directory matches (case-sensitive)."""
        conn = self.connect()
        row = conn.execute("SELECT * FROM sessions WHERE directory=?", (directory,)).fetchone()
        if row is None:
            return None
        return Session(
            id=row[0],
            name=row[1],
            directory=row[2],
            status=row[3],
            created_at=row[4],
            updated_at=row[5],
            image_count=row[6] or 0,
            detector_type=row[7] or "SIFT",
        )

    def get_project_session(self, session_id: str) -> Optional[Session]:
        """Alias for get_session — lookup by session/project id."""
        return self.get_session(session_id)

    def update_session_status(self, session_id: str, status: str, updated_at: Optional[str] = None) -> None:
        """Update only the status field (and updated_at)."""
        conn = self.connect()
        now = updated_at or _now_utc_iso()
        conn.execute(
            "UPDATE sessions SET status=?, updated_at=? WHERE id=?",
            (status, now, session_id),
        )
        conn.commit()

    def set_image_count(self, session_id: str, count: int) -> None:
        """Update only the image_count field."""
        conn = self.connect()
        conn.execute(
            "UPDATE sessions SET image_count=?, updated_at=? WHERE id=?",
            (count, _now_utc_iso(), session_id),
        )
        conn.commit()

    def clear_session_data(self, session_id: str) -> None:
        """Delete derived analysis rows (images, pairs, selection) for a session."""
        conn = self.connect()
        conn.execute("DELETE FROM image_pairs WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM selected_subset WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM images WHERE session_id=?", (session_id,))
        conn.commit()

    def record_checkpoint(
        self,
        session_id: str,
        stage: str,
        progress: float,
        message: str,
        payload: Optional[str] = None,
    ) -> None:
        conn = self.connect()
        conn.execute(
            "INSERT OR REPLACE INTO analysis_checkpoints "
            "(session_id, stage, progress, message, payload, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, stage, float(progress), message, payload or "{}", _now_utc_iso()),
        )
        conn.commit()

    def get_checkpoint(self, session_id: str) -> Optional[dict]:
        conn = self.connect()
        row = conn.execute(
            "SELECT session_id, stage, progress, message, payload, updated_at "
            "FROM analysis_checkpoints WHERE session_id=?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "session_id": row[0],
            "stage": row[1],
            "progress": row[2],
            "message": row[3],
            "payload": row[4],
            "updated_at": row[5],
        }

    def clear_checkpoint(self, session_id: str) -> None:
        conn = self.connect()
        conn.execute("DELETE FROM analysis_checkpoints WHERE session_id=?", (session_id,))
        conn.commit()

    def delete_session(self, session_id: str) -> None:
        """Delete a session and all its associated records."""
        conn = self.connect()
        conn.execute("DELETE FROM image_pairs WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM selected_subset WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM images WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
        conn.commit()

    def list_sessions(self) -> List[Session]:
        """Return all sessions as Session objects."""
        conn = self.connect()
        rows = conn.execute("SELECT * FROM sessions ORDER BY created_at DESC").fetchall()
        return [
            Session(
                id=r[0], name=r[1], directory=r[2], status=r[3],
                created_at=r[4], updated_at=r[5],
                image_count=r[6] or 0, detector_type=r[7] or "SIFT",
                pair_count=r[8] if len(r) > 8 and r[8] is not None else 0,
            )
            for r in rows
        ]

    def insert_images(self, images: Sequence[tuple]) -> None:
        """Bulk insert image records. Each tuple matches INSERT columns."""
        conn = self.connect()
        conn.executemany(
            "INSERT INTO images (session_id,filename,full_path,width,height,format,file_size,"
            "exif_gps_lat,exif_gps_lon,focal_length_mm,orientation_deg,feature_count,descriptor_file,scanned_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            images,
        )
        conn.commit()

    def insert_pairs(self, pairs: Sequence[tuple]) -> None:
        """Bulk insert pairwise match results."""
        conn = self.connect()
        conn.executemany(
            "INSERT INTO image_pairs (session_id,image_a,image_b,match_count,inlier_count,"
            "valid_edge,similarity_score,computed_at) VALUES (?,?,?,?,?,?,?,?)",
            pairs,
        )
        conn.commit()

    def insert_selection(self, session_id: str, filename: str, added_for: str, coverage: float) -> None:
        """Record a selected image."""
        conn = self.connect()
        conn.execute(
            "INSERT OR IGNORE INTO selected_subset (session_id,filename,added_for,coverage_contribution) VALUES (?,?,?,?)",
            (session_id, filename, added_for, coverage),
        )
        conn.commit()

    def get_session_images(self, session_id: str) -> List[tuple]:
        """Get all image records for a session."""
        conn = self.connect()
        return conn.execute("SELECT * FROM images WHERE session_id=?", (session_id,)).fetchall()

    def get_session_pairs(self, session_id: str) -> List[tuple]:
        """Get all pair records for a session."""
        conn = self.connect()
        return conn.execute("SELECT * FROM image_pairs WHERE session_id=?", (session_id,)).fetchall()

    def get_session_selection(self, session_id: str) -> List[str]:
        """Get filenames of selected subset."""
        conn = self.connect()
        rows = conn.execute("SELECT filename FROM selected_subset WHERE session_id=? ORDER BY filename", (session_id,)).fetchall()
        return [r[0] for r in rows]

class SessionManager:
    """High-level wrapper around AnalysisDB for session lifecycle management."""

    def __init__(self, db_path: Optional[str] = None):
        self._db = AnalysisDB(db_path)
        self._current: Optional[Session] = None

    @property
    def current_session(self) -> Optional[Session]:
        return self._current

    @property
    def connected(self) -> bool:
        return self._db.connected

    def create(self, name: str, project_dir: str, detector_type: str = "SIFT") -> Session:
        """Create and activate a new analysis session."""
        session = Session(
            name=name, project_dir=project_dir,
            detector_type=detector_type,
        )
        self._db.create_session(
            project_id=session.id,
            directory=session.project_dir,
            status="imported",
            image_count=0,
            detector_type=detector_type,
        )
        self._current = session
        return session

    def load(self, session_id: str) -> Optional[Session]:
        """Load an existing session."""
        session = self._db.get_session(session_id)
        if session is not None:
            self._current = session
        return session

    @property
    def db(self) -> AnalysisDB:
        return self._db

    def close(self) -> None:
        self._db.close()
