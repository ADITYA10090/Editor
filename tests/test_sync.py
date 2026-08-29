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

    def _download(url, dest, chunk_size=None, token=None):
        calls["download"] += 1
        calls["token"] = token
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

    def _flaky(url, dest, chunk_size=None, token=None):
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


# --- token handling ---------------------------------------------------------


def test_token_prefers_the_environment(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("HF_TOKEN=from_dotenv\n")
    monkeypatch.setenv("HF_TOKEN", "from_env")
    assert hfcache.hf_token(tmp_path) == "from_env"


def test_token_falls_back_to_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    (tmp_path / ".env").write_text(
        "# a comment\n"
        "\n"
        'HF_TOKEN="hf_quoted_value"\n'
        "OTHER=ignored\n"
    )
    assert hfcache.hf_token(tmp_path) == "hf_quoted_value"


def test_token_is_none_when_absent(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert hfcache.hf_token(tmp_path) is None


def test_blank_env_var_does_not_mask_dotenv(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "   ")
    (tmp_path / ".env").write_text("HF_TOKEN=real\n")
    assert hfcache.hf_token(tmp_path) == "real"


def test_token_is_sent_as_a_header_not_in_the_url(monkeypatch, tmp_path):
    """A token in the URL would leak into logs; it must be a header."""
    seen = {}

    class _FakeResponse:
        def read(self, n): return b""
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def _urlopen(request, *args, **kwargs):
        seen["url"] = request.full_url
        seen["auth"] = request.get_header("Authorization")
        return _FakeResponse()

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", _urlopen)

    hfcache.download("https://example.invalid/x.mp4", tmp_path / "x.mp4", token="secret123")

    assert seen["auth"] == "Bearer secret123"
    assert "secret123" not in seen["url"]


def test_no_token_sends_no_auth_header(monkeypatch, tmp_path):
    seen = {}

    class _FakeResponse:
        def read(self, n): return b""
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def _urlopen(request, *args, **kwargs):
        seen["auth"] = request.get_header("Authorization")
        return _FakeResponse()

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", _urlopen)

    hfcache.download("https://example.invalid/x.mp4", tmp_path / "x.mp4")

    assert seen["auth"] is None


def test_sync_passes_the_token_through(conn, store, manifests, fake_fetch, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_private_dataset")
    sync.sync_fetched(conn, manifests)
    assert fake_fetch["token"] == "hf_private_dataset"


def test_sync_works_without_a_token(conn, store, manifests, fake_fetch, monkeypatch):
    """A public dataset must download anonymously."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    sync.sync_fetched(conn, manifests)
    assert fake_fetch["token"] is None
