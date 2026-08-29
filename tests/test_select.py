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
    result, _ = sel.filter_entries([entry(duration=duration)])
    assert bool(result) is kept


@pytest.mark.parametrize("status", ["is_live", "was_live", "is_upcoming", "post_live"])
def test_live_content_is_excluded(status):
    result, stats = sel.filter_entries([entry(live_status=status)])
    assert result == []
    assert stats.live == 1


def test_legacy_boolean_live_flags_are_excluded():
    result, _ = sel.filter_entries([entry(live_status=None, was_live=True)])
    assert result == []


def test_flat_pass_does_not_claim_to_filter_by_age():
    """The regression: flat enumeration has no upload_date, so an age filter here
    did nothing while the summary implied it had run."""
    fresh = entry("fresh000000", upload="20250601")
    stale = entry("stale000000", upload="20200601")
    result, stats = sel.filter_entries([fresh, stale])
    assert len(result) == 2, "the flat pass must not pretend to check age"
    assert "age not checked yet" in stats.summary()
    assert not hasattr(stats, "too_old")


def test_missing_duration_is_dropped():
    result, stats = sel.filter_entries([entry(duration=None)])
    assert result == []
    assert stats.no_duration == 1


def test_flat_pass_summary_never_mentions_unknown_dates():
    """It used to report hundreds "kept with unknown date", implying a real check."""
    _, stats = sel.filter_entries([entry(upload=None) for _ in range(5)])
    assert "unknown date" not in stats.summary()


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
        date_fetcher=lambda vid: date(2026, 1, 1),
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
        date_fetcher=lambda vid: date(2026, 1, 1),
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
        date_fetcher=lambda vid: date(2026, 1, 1),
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


# --- the real age check, after ranking --------------------------------------


def test_take_recent_excludes_old_videos_using_real_dates():
    ranked = [entry("fresh000000", views=100), entry("stale000000", views=90)]
    dates = {"fresh000000": date(2025, 6, 1), "stale000000": date(2020, 6, 1)}

    chosen, stats = sel.take_recent(ranked, 5, today=TODAY, date_fetcher=dates.get)

    assert [e["id"] for e in chosen] == ["fresh000000"]
    assert stats.too_old == 1
    assert stats.kept == 1


def test_take_recent_steps_past_old_videos_to_fill_top_n():
    """Filtering after ranking must still yield N, not N-minus-the-rejects."""
    ranked = [entry(f"v{i:010d}", views=100 - i) for i in range(6)]
    old = {"v0000000000", "v0000000002"}
    fetcher = lambda vid: date(2019, 1, 1) if vid in old else date(2025, 1, 1)

    chosen, stats = sel.take_recent(ranked, 3, today=TODAY, date_fetcher=fetcher)

    assert len(chosen) == 3
    assert not any(e["id"] in old for e in chosen)
    assert stats.too_old == 2


def test_take_recent_stops_early_rather_than_checking_everything():
    """The cost must be bounded by top_n, not by channel size."""
    ranked = [entry(f"v{i:010d}", views=1000 - i) for i in range(500)]
    calls = []

    def counting_fetcher(vid):
        calls.append(vid)
        return date(2025, 1, 1)

    chosen, stats = sel.take_recent(ranked, 5, today=TODAY, date_fetcher=counting_fetcher)

    assert len(chosen) == 5
    assert len(calls) == 5, "should stop as soon as top_n pass, not scan the channel"
    assert stats.checked == 5


def test_take_recent_keeps_a_video_whose_date_lookup_fails():
    """A lookup error must not silently drop a video that may be perfectly fine."""
    def boom(vid):
        raise RuntimeError("rate limited")

    chosen, stats = sel.take_recent([entry("v0000000001")], 5, today=TODAY, date_fetcher=boom)

    assert len(chosen) == 1
    assert stats.errors == 1
    assert stats.unknown_kept == 1


def test_take_recent_keeps_a_video_with_no_date_available():
    chosen, stats = sel.take_recent(
        [entry("v0000000001")], 5, today=TODAY, date_fetcher=lambda vid: None
    )
    assert len(chosen) == 1
    assert stats.unknown_kept == 1
    assert stats.too_old == 0


def test_take_recent_records_the_resolved_date_on_the_entry():
    chosen, _ = sel.take_recent(
        [entry("v0000000001", upload=None)], 5, today=TODAY,
        date_fetcher=lambda vid: date(2025, 3, 4),
    )
    assert chosen[0]["upload_date"] == "20250304"


def test_date_stats_summary_reports_what_actually_ran():
    stats = sel.DateStats(checked=10, kept=8, too_old=2)
    assert "age checked on 10" in stats.summary()
    assert "8 within 3y" in stats.summary()
    assert "2 too old" in stats.summary()


def test_skipped_date_check_says_so_loudly():
    assert "NOT APPLIED" in sel.DateStats(skipped=True).summary()


def test_select_with_skip_date_check_records_it_in_the_json(tmp_path):
    selection = sel.select(
        ["https://youtube.com/@one/videos"],
        top_n=2,
        root=tmp_path,
        enumerator=lambda url: [entry(f"v{i:010d}", views=i) for i in range(3)],
        skip_date_check=True,
    )
    assert selection["filters"]["age_filter_applied"] is False
    assert selection["filters"]["max_age_years"] is None


def test_select_with_the_date_check_records_it_in_the_json(tmp_path):
    selection = sel.select(
        ["https://youtube.com/@one/videos"],
        top_n=2,
        root=tmp_path,
        enumerator=lambda url: [entry(f"v{i:010d}", views=i) for i in range(3)],
        date_fetcher=lambda vid: date(2025, 1, 1),
    )
    assert selection["filters"]["age_filter_applied"] is True
    assert selection["filters"]["max_age_years"] == 3


def test_select_actually_drops_old_videos_end_to_end(tmp_path):
    """The whole point: an old video must not reach videos.txt."""
    def enumerator(url):
        return [entry("newvideo001", views=100), entry("oldvideo001", views=99)]

    sel.select(
        ["https://youtube.com/@one/videos"],
        top_n=5,
        root=tmp_path,
        enumerator=enumerator,
        date_fetcher=lambda vid: date(2019, 1, 1) if vid.startswith("old") else date(2025, 1, 1),
    )

    videos_txt = (tmp_path / "videos.txt").read_text()
    assert "newvideo001" in videos_txt
    assert "oldvideo001" not in videos_txt
