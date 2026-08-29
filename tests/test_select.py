"""Channel selection — filtering and ranking, entirely offline."""

import json
from datetime import date

import pytest

from vedit import select as sel


def entry(video_id="aaaaaaaaaaa", duration=600, views=1000, upload="20250101", **extra):
    base = {
        "id": video_id,
        "title": f"video {video_id}",
        "duration": duration,
        "view_count": views,
        "upload_date": upload,
        "live_status": "not_live",
    }
    base.update(extra)
    return base


TODAY = date(2026, 8, 29)


def test_parses_channels_with_comments():
    urls = sel.parse_channels(
        "# heading\n"
        "https://www.youtube.com/@a/videos\n"
        "\n"
        "https://www.youtube.com/@b/videos  # note\n"
        "  # indented\n"
    )
    assert urls == [
        "https://www.youtube.com/@a/videos",
        "https://www.youtube.com/@b/videos",
    ]


def test_repo_channels_txt_lists_the_three_channels():
    urls = sel.parse_channels_file("channels.txt")
    assert len(urls) == 3
    assert any("slayypoint" in u for u in urls)
    assert any("triggeredinsaan" in u for u in urls)
    assert any("Thugesh" in u for u in urls)


@pytest.mark.parametrize("duration,kept", [
    (359, False),   # just under 6 min
    (360, True),    # exactly the lower bound
    (600, True),
    (1200, True),   # exactly the upper bound
    (1201, False),  # just over 20 min
])
def test_duration_bounds_are_inclusive(duration, kept):
    result, _ = sel.filter_entries([entry(duration=duration)], today=TODAY)
    assert bool(result) is kept


@pytest.mark.parametrize("status", ["is_live", "was_live", "is_upcoming", "post_live"])
def test_live_content_is_excluded(status):
    result, stats = sel.filter_entries([entry(live_status=status)], today=TODAY)
    assert result == []
    assert stats.live == 1


def test_legacy_boolean_live_flags_are_excluded():
    result, _ = sel.filter_entries([entry(live_status=None, was_live=True)], today=TODAY)
    assert result == []


def test_videos_older_than_three_years_are_excluded():
    fresh = entry("fresh000000", upload="20250601")
    stale = entry("stale000000", upload="20200601")
    result, stats = sel.filter_entries([fresh, stale], today=TODAY)
    assert [e["id"] for e in result] == ["fresh000000"]
    assert stats.too_old == 1


def test_missing_duration_is_dropped():
    result, stats = sel.filter_entries([entry(duration=None)], today=TODAY)
    assert result == []
    assert stats.no_duration == 1


def test_unknown_upload_date_is_kept_but_counted():
    """Flat enumeration often omits the date; dropping those loses whole channels."""
    result, stats = sel.filter_entries([entry(upload=None)], today=TODAY)
    assert len(result) == 1
    assert stats.unknown_date_kept == 1


def test_ranking_is_by_views_desc_and_takes_top_n():
    entries = [
        entry("low00000000", views=10),
        entry("high0000000", views=9000),
        entry("mid00000000", views=500),
    ]
    assert [e["id"] for e in sel.rank_and_take(entries, 2)] == ["high0000000", "mid00000000"]


def test_missing_view_count_sorts_last_without_crashing():
    entries = [entry("noviews0000", views=None), entry("hasviews000", views=5)]
    assert [e["id"] for e in sel.rank_and_take(entries, 2)] == ["hasviews000", "noviews0000"]


def test_select_writes_both_outputs(tmp_path):
    def fake_enumerator(url):
        return [entry(f"{'a' if 'one' in url else 'b'}{i:010d}", views=i) for i in range(5)]

    selection = sel.select(
        ["https://youtube.com/@one/videos", "https://youtube.com/@two/videos"],
        top_n=2,
        root=tmp_path,
        enumerator=fake_enumerator,
    )

    videos_txt = (tmp_path / "videos.txt").read_text()
    assert videos_txt.count("https://www.youtube.com/watch?v=") == 4
    assert "# https://youtube.com/@one/videos" in videos_txt

    on_disk = json.loads((tmp_path / "selection.json").read_text())
    assert on_disk == selection
    assert selection["top_per_channel"] == 2
    assert [c["count"] for c in selection["channels"]] == [2, 2]


def test_videos_txt_output_is_parseable_by_the_fetch_side(tmp_path):
    """select writes what fetch reads — the two must agree."""
    from vedit.videos import parse_videos_file

    sel.select(
        ["https://youtube.com/@one/videos"],
        top_n=3,
        root=tmp_path,
        enumerator=lambda url: [entry(f"vid{i:08d}", views=i) for i in range(3)],
    )
    parsed = parse_videos_file(tmp_path / "videos.txt")
    assert len(parsed) == 3
    assert all(p["video_id"].startswith("vid") for p in parsed)


def test_one_failing_channel_does_not_abort_the_rest(tmp_path, caplog):
    def flaky(url):
        if "dead" in url:
            raise RuntimeError("channel not found")
        return [entry("good0000000", views=1)]

    selection = sel.select(
        ["https://youtube.com/@dead/videos", "https://youtube.com/@good/videos"],
        top_n=5,
        root=tmp_path,
        enumerator=flaky,
    )

    counts = {c["channel"]: c["count"] for c in selection["channels"]}
    assert counts["https://youtube.com/@dead/videos"] == 0
    assert counts["https://youtube.com/@good/videos"] == 1


def test_channel_of_playlists_is_flattened(monkeypatch):
    """A channel URL can return Videos/Shorts/Live tabs rather than videos."""
    nested = {
        "entries": [
            {"_type": "playlist", "entries": [entry("nested00001")]},
            {"_type": "playlist", "entries": [entry("nested00002")]},
        ]
    }

    class FakeYDL:
        def __init__(self, opts): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def extract_info(self, url, download=False): return nested

    fake_module = type("m", (), {"YoutubeDL": FakeYDL})
    monkeypatch.setitem(__import__("sys").modules, "yt_dlp", fake_module)

    entries = sel.enumerate_channel("https://youtube.com/@x")
    assert [e["id"] for e in entries] == ["nested00001", "nested00002"]
