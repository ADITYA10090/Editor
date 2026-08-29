"""The Kaggle-side fetch loop, with HF and yt-dlp stubbed."""

import pytest

from vedit import fetch, hfcache


class FakeApi:
    """Stands in for HfApi: records uploads, answers existence checks."""

    def __init__(self, existing=()):
        self.existing = set(existing)
        self.uploads = []
        self.created = []

    def create_repo(self, repo_id, repo_type=None, exist_ok=False):
        self.created.append(repo_id)

    def file_exists(self, repo_id, filename, repo_type=None):
        return filename in self.existing

    def upload_file(self, path_or_fileobj=None, path_in_repo=None, repo_id=None,
                    repo_type=None, commit_message=None):
        self.uploads.append(path_in_repo)
        self.existing.add(path_in_repo)


@pytest.fixture
def stub_pipeline(monkeypatch, sample_mp4, tmp_path):
    """Make download/probe/hash deterministic and offline."""
    calls = {"download": []}

    def _download(url, video_id, workdir):
        calls["download"].append(video_id)
        dest = workdir / f"{video_id}.mp4"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(sample_mp4.read_bytes())
        return dest

    monkeypatch.setattr(fetch, "download", _download)
    monkeypatch.setattr(fetch, "probe_duration", lambda p: 42.0)
    monkeypatch.setattr(fetch, "detect_extension", lambda p: "mp4")
    monkeypatch.setattr(fetch, "sha256_file", lambda p: "d" * 64)
    return calls


def entries(*ids):
    return [{"url": f"https://youtu.be/{i}", "video_id": i} for i in ids]


def test_fetches_and_writes_a_manifest(tmp_path, monkeypatch, stub_pipeline):
    api = FakeApi()
    monkeypatch.setattr(fetch, "_api", lambda dataset, token: api)

    (result,) = fetch.fetch_all(entries("aaaaaaaaaaa"), root=tmp_path, token="tok")

    assert result.status == "fetched"
    assert api.uploads == ["aaaaaaaaaaa.mp4"]

    manifest = hfcache.read_manifest(hfcache.manifest_path("aaaaaaaaaaa", tmp_path))
    assert manifest["video_id"] == "aaaaaaaaaaa"
    assert manifest["format"] == "mp4"
    assert manifest["duration"] == 42.0
    assert manifest["hf_url"].endswith("aaaaaaaaaaa.mp4")


def test_manifest_shape_is_what_sync_fetched_reads(tmp_path, monkeypatch, stub_pipeline):
    """The producer changed from Actions to Kaggle; the contract must not."""
    api = FakeApi()
    monkeypatch.setattr(fetch, "_api", lambda dataset, token: api)
    fetch.fetch_all(entries("aaaaaaaaaaa"), root=tmp_path, token="tok")

    (entry,) = hfcache.read_manifests(tmp_path)
    assert set(entry) == {"video_id", "hf_url", "format", "duration", "sha256"}


def test_already_cached_video_is_skipped(tmp_path, monkeypatch, stub_pipeline):
    api = FakeApi(existing=["aaaaaaaaaaa.mp4"])
    monkeypatch.setattr(fetch, "_api", lambda dataset, token: api)
    hfcache.write_manifest("aaaaaaaaaaa", "https://x/y.mp4", "mp4", 1.0, "e" * 64, root=tmp_path)

    (result,) = fetch.fetch_all(entries("aaaaaaaaaaa"), root=tmp_path, token="tok")

    assert result.status == "skipped"
    assert stub_pipeline["download"] == []
    assert api.uploads == []


def test_cached_without_a_manifest_is_refetched(tmp_path, monkeypatch, stub_pipeline):
    """A missing manifest means sync-fetched cannot see it — repair rather than skip."""
    api = FakeApi(existing=["aaaaaaaaaaa.mp4"])
    monkeypatch.setattr(fetch, "_api", lambda dataset, token: api)

    (result,) = fetch.fetch_all(entries("aaaaaaaaaaa"), root=tmp_path, token="tok")

    assert result.status == "fetched"
    assert hfcache.manifest_path("aaaaaaaaaaa", tmp_path).exists()


def test_one_failure_does_not_end_the_batch(tmp_path, monkeypatch, sample_mp4):
    api = FakeApi()
    monkeypatch.setattr(fetch, "_api", lambda dataset, token: api)
    monkeypatch.setattr(fetch, "probe_duration", lambda p: 1.0)
    monkeypatch.setattr(fetch, "detect_extension", lambda p: "mp4")
    monkeypatch.setattr(fetch, "sha256_file", lambda p: "f" * 64)

    def flaky(url, video_id, workdir):
        if video_id == "bbbbbbbbbbb":
            raise RuntimeError("blocked by youtube")
        dest = workdir / f"{video_id}.mp4"
        dest.write_bytes(sample_mp4.read_bytes())
        return dest

    monkeypatch.setattr(fetch, "download", flaky)

    results = fetch.fetch_all(
        entries("aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc"), root=tmp_path, token="tok"
    )

    assert [r.status for r in results] == ["fetched", "failed", "fetched"]
    assert "blocked by youtube" in [r.error for r in results if r.error][0]
    assert sorted(api.uploads) == ["aaaaaaaaaaa.mp4", "ccccccccccc.mp4"]


def test_missing_token_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(fetch.FetchError, match="HF_TOKEN"):
        fetch.fetch_all(entries("aaaaaaaaaaa"), root=tmp_path)


# --- --force-refetch --------------------------------------------------------


def test_force_refetch_overwrites_an_already_cached_video(tmp_path, monkeypatch, stub_pipeline):
    """Needed because the cached videos are AV1 and cannot be analysed."""
    api = FakeApi(existing=["aaaaaaaaaaa.mp4"])
    monkeypatch.setattr(fetch, "_api", lambda dataset, token: api)
    hfcache.write_manifest("aaaaaaaaaaa", "https://x/y.mp4", "mp4", 1.0, "e" * 64, root=tmp_path)

    (result,) = fetch.fetch_all(
        entries("aaaaaaaaaaa"), root=tmp_path, token="tok", force=True
    )

    assert result.status == "fetched"
    assert stub_pipeline["download"] == ["aaaaaaaaaaa"]
    assert api.uploads == ["aaaaaaaaaaa.mp4"]


def test_force_refetch_rewrites_the_manifest(tmp_path, monkeypatch, stub_pipeline):
    api = FakeApi(existing=["aaaaaaaaaaa.mp4"])
    monkeypatch.setattr(fetch, "_api", lambda dataset, token: api)
    hfcache.write_manifest("aaaaaaaaaaa", "https://stale/y.mp4", "webm", 9.0, "0" * 64,
                           root=tmp_path)

    fetch.fetch_all(entries("aaaaaaaaaaa"), root=tmp_path, token="tok", force=True)

    manifest = hfcache.read_manifest(hfcache.manifest_path("aaaaaaaaaaa", tmp_path))
    assert manifest["duration"] == 42.0, "the stale manifest must be replaced"
    assert manifest["sha256"] == "d" * 64


def test_without_force_the_same_video_is_still_skipped(tmp_path, monkeypatch, stub_pipeline):
    api = FakeApi(existing=["aaaaaaaaaaa.mp4"])
    monkeypatch.setattr(fetch, "_api", lambda dataset, token: api)
    hfcache.write_manifest("aaaaaaaaaaa", "https://x/y.mp4", "mp4", 1.0, "e" * 64, root=tmp_path)

    (result,) = fetch.fetch_all(entries("aaaaaaaaaaa"), root=tmp_path, token="tok")

    assert result.status == "skipped"
    assert stub_pipeline["download"] == []
