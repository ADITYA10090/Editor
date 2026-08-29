"""Container detection, against real files produced by ffmpeg."""

import pytest

from vedit.media import MediaError, detect_extension


def test_detects_webm(sample_webm):
    assert detect_extension(sample_webm) == "webm"


def test_detects_mp4(sample_mp4):
    assert detect_extension(sample_mp4) == "mp4"


def test_detects_mkv(sample_mkv):
    """MKV and WebM share a container — only the EBML DocType separates them."""
    assert detect_extension(sample_mkv) == "mkv"


def test_extension_comes_from_bytes_not_filename(sample_webm, tmp_path):
    lying = tmp_path / "actually_webm.mp4"
    lying.write_bytes(sample_webm.read_bytes())
    assert detect_extension(lying) == "webm"


def test_unreadable_file_raises(tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"this is not a media file at all")
    with pytest.raises(MediaError):
        detect_extension(junk)
