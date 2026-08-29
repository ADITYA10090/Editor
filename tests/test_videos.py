"""videos.txt parsing."""

import pytest

from vedit.videos import VideoListError, parse_videos, parse_videos_file


def test_parses_urls_and_ids():
    entries = parse_videos(
        "https://m.youtube.com/watch?v=m0FYJ3s67hg\n"
        "https://youtu.be/abcdefghijk\n"
    )
    assert entries == [
        {"url": "https://m.youtube.com/watch?v=m0FYJ3s67hg", "video_id": "m0FYJ3s67hg"},
        {"url": "https://youtu.be/abcdefghijk", "video_id": "abcdefghijk"},
    ]


def test_skips_comments_and_blank_lines():
    entries = parse_videos(
        "# a heading\n"
        "\n"
        "   \n"
        "https://youtu.be/abcdefghijk  # trailing note\n"
        "  # indented comment\n"
    )
    assert [e["video_id"] for e in entries] == ["abcdefghijk"]
    assert entries[0]["url"] == "https://youtu.be/abcdefghijk"


def test_hash_inside_a_url_is_not_a_comment():
    """A '#' fragment must survive — only ' #' or a leading '#' starts a comment."""
    entries = parse_videos("https://www.youtube.com/watch?v=abcdefghijk#t=30\n")
    assert entries[0]["url"] == "https://www.youtube.com/watch?v=abcdefghijk#t=30"
    assert entries[0]["video_id"] == "abcdefghijk"


def test_duplicates_are_collapsed():
    entries = parse_videos(
        "https://youtu.be/abcdefghijk\n"
        "https://www.youtube.com/watch?v=abcdefghijk\n"
    )
    assert len(entries) == 1


def test_unparseable_url_raises_with_line_number():
    with pytest.raises(VideoListError, match="line 2"):
        parse_videos("https://youtu.be/abcdefghijk\nnot-a-youtube-url\n")


def test_empty_file_yields_no_entries(tmp_path):
    path = tmp_path / "videos.txt"
    path.write_text("# nothing yet\n")
    assert parse_videos_file(path) == []


def test_missing_file_raises(tmp_path):
    with pytest.raises(VideoListError, match="no such file"):
        parse_videos_file(tmp_path / "absent.txt")


def test_repo_videos_txt_is_valid():
    """The checked-in list must always parse — the workflow depends on it."""
    entries = parse_videos_file("videos.txt")
    assert {"url": "https://m.youtube.com/watch?v=m0FYJ3s67hg",
            "video_id": "m0FYJ3s67hg"} in entries
