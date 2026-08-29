import shutil
import subprocess

import pytest

from vedit import db

_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


def _synth(path, *args):
    """Generate a tiny real media file so container sniffing has something true to read."""
    if not _HAS_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=160x120:rate=15:duration=1",
            *args,
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


@pytest.fixture
def sample_webm(tmp_path):
    return _synth(tmp_path / "sample.webm", "-c:v", "libvpx-vp9", "-b:v", "50k")


@pytest.fixture
def sample_mp4(tmp_path):
    return _synth(tmp_path / "sample.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p")


@pytest.fixture
def sample_mkv(tmp_path):
    return _synth(tmp_path / "sample.mkv", "-c:v", "libx264", "-pix_fmt", "yuv420p")


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Point the store (and therefore the db) at a temp dir for each test."""
    monkeypatch.setenv("VEDIT_STORE", str(tmp_path))
    return tmp_path


@pytest.fixture
def conn(store):
    connection = db.connect()
    yield connection
    connection.close()
