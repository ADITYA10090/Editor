"""sync-fetched: pulling CI-fetched sources into the local store."""

import json

import pytest

from vedit import hfcache, sync
from vedit.ingest import ingest_file

VIDEO_ID = "abcdefghijk"


@pytest.fixture
def manifests(tmp_path):
    """A manifests/ tree as the fetch workflow would commit it."""
    root = tmp_path / "repo"
    hfcache.write_manifest(
        video_id=VIDEO_ID,
        hf_url=hfcache.hf_resolve_url(VIDEO_ID),
        fmt="mp4",
        duration=12.5,
        sha256="a" * 64,
        root=root,
    )
    return root


@pytest.fixture
def fake_fetch(monkeypatch, sample_mp4):
    """Stand in for the HF download; count how many times it is called."""
    calls = {"download": 0}

    def _download(url, dest, chunk_size=None):
        calls["download"] += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(sample_mp4.read_bytes())
        return dest

    monkeypatch.setattr(sync.hfcache, "download", _download)
    return calls


def test_manifest_round_trips(tmp_path):
    hfcache.write_manifest(
        video_id=VIDEO_ID,
        hf_url="https://example.invalid/x.mp4",
        fmt="webm",
        duration=1.5,
        sha256="b" * 64,
        root=tmp_path,
    )
    (entry,) = hfcache.read_manifests(tmp_path)
    assert entry["video_id"] == VIDEO_ID
    assert entry["format"] == "webm"
    assert entry["duration"] == 1.5


def test_hf_url_shape():
    assert hfcache.hf_resolve_url("xyz") == (
        "https://huggingface.co/datasets/aksklhere/vedit-raw-cache/resolve/main/xyz.mp4"
    )


def test_no_manifests_is_not_an_error(conn, tmp_path):
    assert sync.sync_fetched(conn, tmp_path) == []


def test_sync_ingests_a_new_video(conn, store, manifests, fake_fetch):
    (result,) = sync.sync_fetched(conn, manifests)

    assert result.skipped is False
    assert result.error is None
    assert fake_fetch["download"] == 1

    row = conn.execute("SELECT * FROM manifest WHERE video_id = ?", (VIDEO_ID,)).fetchone()
    assert row is not None
    # Provenance is the HF url it actually came from.
    assert row["url"] == hfcache.hf_resolve_url(VIDEO_ID)
    # Format is sniffed locally, not trusted from the manifest json.
    assert row["format"] == "mp4"


def test_sync_is_idempotent(conn, store, manifests, fake_fetch):
    sync.sync_fetched(conn, manifests)
    (second,) = sync.sync_fetched(conn, manifests)

    assert second.skipped is True
    assert fake_fetch["download"] == 1, "a second sync must not re-download"
    assert conn.execute("SELECT COUNT(*) FROM manifest").fetchone()[0] == 1


def test_sync_skips_videos_already_ingested_by_other_means(
    conn, store, manifests, fake_fetch, sample_mp4
):
    """A video ingested via --file must not be re-fetched from HF."""
    ingest_file(conn, sample_mp4, VIDEO_ID)

    (result,) = sync.sync_fetched(conn, manifests)

    assert result.skipped is True
    assert fake_fetch["download"] == 0


def test_one_failure_does_not_abandon_the_rest(conn, store, manifests, monkeypatch, sample_mp4):
    hfcache.write_manifest(
        video_id="zzzzzzzzzzz",
        hf_url=hfcache.hf_resolve_url("zzzzzzzzzzz"),
        fmt="mp4",
        duration=1.0,
        sha256="c" * 64,
        root=manifests,
    )

    def _flaky(url, dest, chunk_size=None):
        if "zzzz" in url:
            raise OSError("connection reset")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(sample_mp4.read_bytes())
        return dest

    monkeypatch.setattr(sync.hfcache, "download", _flaky)

    results = sync.sync_fetched(conn, manifests)

    assert len(results) == 2
    good = [r for r in results if r.video_id == VIDEO_ID][0]
    bad = [r for r in results if r.video_id == "zzzzzzzzzzz"][0]
    assert good.error is None
    assert "connection reset" in bad.error
    # The good one still landed.
    assert conn.execute("SELECT COUNT(*) FROM manifest").fetchone()[0] == 1


def test_malformed_manifest_is_rejected(tmp_path):
    directory = tmp_path / "manifests"
    directory.mkdir()
    (directory / "bad.json").write_text(json.dumps({"video_id": "x"}))
    with pytest.raises(ValueError, match="hf_url"):
        hfcache.read_manifests(tmp_path)
