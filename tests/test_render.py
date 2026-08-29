"""Jobs-table uniqueness and render idempotency, with ffmpeg stubbed out."""

import sqlite3
from datetime import datetime, timezone

import pytest

from vedit import render as render_mod

VIDEO_ID = "fake123"
JOB_KEY = (VIDEO_ID, render_mod.STAGE, render_mod.CODE_VERSION, render_mod.CONFIG_HASH)


def _insert_job(conn, state="done", artifact_path="/tmp/out.mp4"):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return conn.execute(
        """
        INSERT INTO jobs
            (video_id, stage, code_version, config_hash, state, attempts,
             artifact_path, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
        """,
        (*JOB_KEY, state, artifact_path, now, now),
    )


@pytest.fixture
def manifest_row(conn, store):
    src = store / "raw" / f"{VIDEO_ID}.mp4"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"not really an mp4")
    conn.execute(
        """
        INSERT INTO manifest
            (video_id, url, format, duration_seconds, sha256, downloaded_at, local_path)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (VIDEO_ID, "https://example.com/v", "137+140", 12.5, "a" * 64,
         "2026-01-01T00:00:00+00:00", str(src)),
    )
    conn.commit()
    return src


@pytest.fixture
def fake_transcode(monkeypatch):
    calls = {"transcode": 0}

    def _transcode(src, dest, crf=23):
        calls["transcode"] += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"rendered")

    monkeypatch.setattr(render_mod, "transcode", _transcode)
    return calls


def test_jobs_unique_constraint_blocks_duplicate_key(conn):
    _insert_job(conn)
    conn.commit()
    with pytest.raises(sqlite3.IntegrityError):
        _insert_job(conn)


def test_jobs_unique_constraint_allows_different_code_version(conn):
    _insert_job(conn)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # Same video and stage, different code_version — a distinct job, must be allowed.
    conn.execute(
        """
        INSERT INTO jobs
            (video_id, stage, code_version, config_hash, state, attempts,
             artifact_path, created_at, updated_at)
        VALUES (?, ?, 'v1', ?, 'done', 1, '/tmp/out-v1.mp4', ?, ?)
        """,
        (VIDEO_ID, render_mod.STAGE, render_mod.CONFIG_HASH, now, now),
    )
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 2


def test_render_writes_done_job(conn, manifest_row, fake_transcode):
    result = render_mod.render(conn, VIDEO_ID)

    assert result.already_rendered is False
    assert fake_transcode["transcode"] == 1

    row = render_mod.find_job(conn, VIDEO_ID)
    assert row["state"] == "done"
    assert row["stage"] == "render"
    assert row["artifact_path"] == result.artifact_path


def test_second_render_is_idempotent(conn, manifest_row, fake_transcode):
    render_mod.render(conn, VIDEO_ID)
    second = render_mod.render(conn, VIDEO_ID)

    assert second.already_rendered is True
    # One job row, one encode.
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
    assert fake_transcode["transcode"] == 1


def test_failed_render_is_retried_on_next_run(conn, manifest_row, monkeypatch):
    def _boom(src, dest, crf=23):
        raise RuntimeError("ffmpeg exploded")

    monkeypatch.setattr(render_mod, "transcode", _boom)
    with pytest.raises(RuntimeError):
        render_mod.render(conn, VIDEO_ID)

    row = render_mod.find_job(conn, VIDEO_ID)
    assert row["state"] == "failed"
    assert row["attempts"] == 1

    # A failed job is not "already rendered" — it re-runs and reuses the same row.
    def _ok(src, dest, crf=23):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"rendered")

    monkeypatch.setattr(render_mod, "transcode", _ok)
    result = render_mod.render(conn, VIDEO_ID)

    assert result.already_rendered is False
    row = render_mod.find_job(conn, VIDEO_ID)
    assert row["state"] == "done"
    assert row["attempts"] == 2
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1


def test_render_unknown_video_id_errors(conn):
    with pytest.raises(render_mod.RenderError, match="not in the manifest"):
        render_mod.render(conn, "nope")
