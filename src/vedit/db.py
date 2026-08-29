"""SQLite connection helper and schema."""

import os
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS manifest (
    video_id         TEXT PRIMARY KEY,
    url              TEXT NOT NULL,
    format           TEXT,
    duration_seconds REAL,
    sha256           TEXT,
    downloaded_at    TEXT NOT NULL,
    local_path       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id      TEXT NOT NULL,
    stage         TEXT NOT NULL,
    code_version  TEXT NOT NULL,
    config_hash   TEXT NOT NULL,
    state         TEXT NOT NULL CHECK (state IN ('pending', 'running', 'done', 'failed')),
    attempts      INTEGER NOT NULL DEFAULT 0,
    artifact_path TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    UNIQUE (video_id, stage, code_version, config_hash)
);
"""


def store_root() -> Path:
    """Root of the on-disk store. Overridable via VEDIT_STORE (tests use this)."""
    return Path(os.environ.get("VEDIT_STORE", "store"))


def db_path() -> Path:
    return store_root() / "vedit.db"


def connect() -> sqlite3.Connection:
    """Open a connection to the store database, creating the schema if needed."""
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    init_db(conn)
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()
