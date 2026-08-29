"""Ingest idempotency and container detection, with the network stubbed out."""

import pytest

from vedit import ingest as ingest_mod

URL = "https://www.youtube.com/watch?v=fake1234567"
VIDEO_ID = "fake1234567"


@pytest.fixture
def fake_download(monkeypatch, store):
    """Stub yt-dlp and ffprobe; count how many times a download is attempted."""
    calls = {"download": 0}

    def _download(url, video_id):
        calls["download"] += 1
        dest = store / "raw" / f"{video_id}.webm"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"not really a video")
        return dest

    monkeypatch.setattr(ingest_mod, "download", _download)
    monkeypatch.setattr(ingest_mod, "probe_duration", lambda path: 12.5)
    monkeypatch.setattr(ingest_mod, "detect_extension", lambda path: "webm")
    return calls


def test_first_ingest_writes_manifest_row(conn, fake_download):
    result = ingest_mod.ingest_url(conn, URL)

    assert result.already_ingested is False
    assert result.video_id == VIDEO_ID
    assert result.duration_seconds == 12.5
    assert result.extension == "webm"
    assert len(result.sha256) == 64
    assert fake_download["download"] == 1

    rows = conn.execute("SELECT * FROM manifest").fetchall()
    assert len(rows) == 1
    assert rows[0]["url"] == URL
    # `format` holds the real container, not a yt-dlp format id.
    assert rows[0]["format"] == "webm"
    assert rows[0]["local_path"].endswith(f"{VIDEO_ID}.webm")


def test_second_ingest_is_idempotent(conn, fake_download):
    first = ingest_mod.ingest_url(conn, URL)
    second = ingest_mod.ingest_url(conn, URL)

    assert second.already_ingested is True
    # No duplicate row, and no second download.
    count = conn.execute("SELECT COUNT(*) FROM manifest").fetchone()[0]
    assert count == 1
    assert fake_download["download"] == 1
    assert second.sha256 == first.sha256
    assert second.extension == first.extension


def test_manifest_primary_key_rejects_duplicate_video_id(conn, fake_download):
    import sqlite3

    ingest_mod.ingest_url(conn, URL)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO manifest
                (video_id, url, format, duration_seconds, sha256, downloaded_at, local_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (VIDEO_ID, URL, "webm", 12.5, "x" * 64, "2026-01-01T00:00:00+00:00", "/tmp/x.webm"),
        )


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://m.youtube.com/watch?v=m0FYJ3s67hg", "m0FYJ3s67hg"),
        ("https://www.youtube.com/watch?v=m0FYJ3s67hg&t=30s", "m0FYJ3s67hg"),
        ("https://youtube.com/watch?v=m0FYJ3s67hg", "m0FYJ3s67hg"),
        ("https://youtu.be/m0FYJ3s67hg", "m0FYJ3s67hg"),
        ("https://www.youtube.com/shorts/m0FYJ3s67hg", "m0FYJ3s67hg"),
        ("https://www.youtube.com/embed/m0FYJ3s67hg", "m0FYJ3s67hg"),
        ("https://example.com/video.mp4", None),
        ("https://www.youtube.com/watch?v=tooshort", None),
        ("https://www.youtube.com/playlist?list=PL123", None),
    ],
)
def test_video_id_from_url(url, expected):
    assert ingest_mod.video_id_from_url(url) == expected


def test_reingest_does_not_touch_the_network(conn, fake_download, monkeypatch):
    """A known-URL re-ingest must short-circuit on the manifest, not yt-dlp."""
    url = "https://m.youtube.com/watch?v=m0FYJ3s67hg"

    first = ingest_mod.ingest_url(conn, url)
    assert first.already_ingested is False

    def _explode(*args, **kwargs):
        raise AssertionError("yt-dlp must not be called on a re-ingest")

    monkeypatch.setattr(ingest_mod, "download", _explode)
    second = ingest_mod.ingest_url(conn, url)

    assert second.already_ingested is True
    assert conn.execute("SELECT COUNT(*) FROM manifest").fetchone()[0] == 1


# --- --file path ------------------------------------------------------------


def test_ingest_file_records_real_container(conn, store, sample_webm):
    result = ingest_mod.ingest_file(conn, sample_webm, "abc12345678")

    assert result.already_ingested is False
    assert result.extension == "webm"
    assert result.local_path.endswith("abc12345678.webm")

    row = conn.execute("SELECT * FROM manifest").fetchone()
    assert row["format"] == "webm"
    assert row["url"].startswith("file://")


def test_ingest_file_ignores_a_misleading_filename(conn, store, sample_webm):
    """A .mp4 name over webm bytes must still be recorded as webm."""
    misnamed = store / "incoming" / "clip.mp4"
    misnamed.parent.mkdir(parents=True, exist_ok=True)
    misnamed.write_bytes(sample_webm.read_bytes())

    result = ingest_mod.ingest_file(conn, misnamed, "abc12345678")

    assert result.extension == "webm"
    assert result.local_path.endswith(".webm")


def test_ingest_file_leaves_the_source_in_place(conn, store, sample_webm):
    ingest_mod.ingest_file(conn, sample_webm, "abc12345678")
    assert sample_webm.exists()
    # And no staging file is left behind.
    assert not list((store / "raw").glob("*.staging"))


def test_ingest_file_is_idempotent(conn, store, sample_webm):
    first = ingest_mod.ingest_file(conn, sample_webm, "abc12345678")
    second = ingest_mod.ingest_file(conn, sample_webm, "abc12345678")

    assert second.already_ingested is True
    assert second.sha256 == first.sha256
    assert conn.execute("SELECT COUNT(*) FROM manifest").fetchone()[0] == 1


def test_ingest_file_missing_path_errors(conn, store):
    with pytest.raises(ingest_mod.IngestError, match="no such file"):
        ingest_mod.ingest_file(conn, store / "nope.webm", "abc12345678")
