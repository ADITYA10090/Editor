"""Ingest idempotency, with the network and ffprobe stubbed out."""

import pytest

from vedit import ingest as ingest_mod

URL = "https://www.youtube.com/watch?v=fake123"
VIDEO_ID = "fake123"


@pytest.fixture
def fake_download(monkeypatch):
    """Stub yt-dlp and ffprobe; count how many times a download is attempted."""
    calls = {"download": 0}

    def _probe_video_id(url):
        return VIDEO_ID

    def _download(url, dest):
        calls["download"] += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"not really an mp4")
        return {"id": VIDEO_ID, "format_id": "137+140"}

    monkeypatch.setattr(ingest_mod, "probe_video_id", _probe_video_id)
    monkeypatch.setattr(ingest_mod, "download", _download)
    monkeypatch.setattr(ingest_mod, "probe_duration", lambda path: 12.5)
    return calls


def test_first_ingest_writes_manifest_row(conn, fake_download):
    result = ingest_mod.ingest(conn, URL)

    assert result.already_ingested is False
    assert result.video_id == VIDEO_ID
    assert result.duration_seconds == 12.5
    assert len(result.sha256) == 64
    assert fake_download["download"] == 1

    rows = conn.execute("SELECT * FROM manifest").fetchall()
    assert len(rows) == 1
    assert rows[0]["url"] == URL
    assert rows[0]["format"] == "137+140"


def test_second_ingest_is_idempotent(conn, fake_download):
    first = ingest_mod.ingest(conn, URL)
    second = ingest_mod.ingest(conn, URL)

    assert second.already_ingested is True
    # No duplicate row, and no second download.
    count = conn.execute("SELECT COUNT(*) FROM manifest").fetchone()[0]
    assert count == 1
    assert fake_download["download"] == 1
    assert second.sha256 == first.sha256
    assert second.duration_seconds == first.duration_seconds


def test_manifest_primary_key_rejects_duplicate_video_id(conn, fake_download):
    import sqlite3

    ingest_mod.ingest(conn, URL)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO manifest
                (video_id, url, format, duration_seconds, sha256, downloaded_at, local_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (VIDEO_ID, URL, "137+140", 12.5, "x" * 64, "2026-01-01T00:00:00+00:00", "/tmp/x.mp4"),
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
    monkeypatch.setattr(ingest_mod, "probe_video_id", ingest_mod.probe_video_id)
    url = "https://m.youtube.com/watch?v=m0FYJ3s67hg"

    first = ingest_mod.ingest(conn, url)
    assert first.already_ingested is False

    def _explode(*args, **kwargs):
        raise AssertionError("yt-dlp must not be called on a re-ingest")

    monkeypatch.setattr(ingest_mod, "download", _explode)
    second = ingest_mod.ingest(conn, url)

    assert second.already_ingested is True
    assert conn.execute("SELECT COUNT(*) FROM manifest").fetchone()[0] == 1
