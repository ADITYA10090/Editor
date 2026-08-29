"""Render stage: produce an output mp4 from a manifest entry.

The EDL is a no-op for now — the whole source is re-encoded. The job row and its
uniqueness constraint are the point: they make a re-run a lookup, not a re-encode.
"""

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import db
from .ingest import lookup as manifest_lookup
from .media import transcode

STAGE = "render"
CODE_VERSION = "v0"
CONFIG_HASH = "noop"
CRF = 23


class RenderError(RuntimeError):
    pass


@dataclass
class RenderResult:
    video_id: str
    artifact_path: str
    already_rendered: bool


def render_path(video_id: str) -> Path:
    return db.store_root() / "render" / f"{video_id}.mp4"


def find_job(conn: sqlite3.Connection, video_id: str) -> Optional[sqlite3.Row]:
    cur = conn.execute(
        """
        SELECT * FROM jobs
        WHERE video_id = ? AND stage = ? AND code_version = ? AND config_hash = ?
        """,
        (video_id, STAGE, CODE_VERSION, CONFIG_HASH),
    )
    return cur.fetchone()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _claim_job(conn: sqlite3.Connection, video_id: str) -> int:
    """Insert or re-open the job row for this key and mark it running."""
    now = _now()
    existing = find_job(conn, video_id)
    if existing is None:
        cur = conn.execute(
            """
            INSERT INTO jobs
                (video_id, stage, code_version, config_hash, state, attempts,
                 artifact_path, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'running', 1, NULL, ?, ?)
            """,
            (video_id, STAGE, CODE_VERSION, CONFIG_HASH, now, now),
        )
        conn.commit()
        return cur.lastrowid

    conn.execute(
        "UPDATE jobs SET state = 'running', attempts = attempts + 1, updated_at = ? WHERE id = ?",
        (now, existing["id"]),
    )
    conn.commit()
    return existing["id"]


def render(conn: sqlite3.Connection, video_id: str) -> RenderResult:
    """Re-encode a manifest entry. Idempotent per (video_id, stage, code_version, config_hash)."""
    entry = manifest_lookup(conn, video_id)
    if entry is None:
        raise RenderError(
            f"video_id {video_id!r} is not in the manifest — run `vedit ingest <url>` first"
        )

    existing = find_job(conn, video_id)
    if existing is not None and existing["state"] == "done":
        return RenderResult(
            video_id=video_id,
            artifact_path=existing["artifact_path"],
            already_rendered=True,
        )

    src = Path(entry["local_path"])
    if not src.exists():
        raise RenderError(f"source file for {video_id} is missing: {src}")

    dest = render_path(video_id)
    job_id = _claim_job(conn, video_id)

    try:
        transcode(src, dest, crf=CRF)
    except Exception:
        conn.execute(
            "UPDATE jobs SET state = 'failed', updated_at = ? WHERE id = ?",
            (_now(), job_id),
        )
        conn.commit()
        raise

    conn.execute(
        "UPDATE jobs SET state = 'done', artifact_path = ?, updated_at = ? WHERE id = ?",
        (str(dest), _now(), job_id),
    )
    conn.commit()

    return RenderResult(video_id=video_id, artifact_path=str(dest), already_rendered=False)
