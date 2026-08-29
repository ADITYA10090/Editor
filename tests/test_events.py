"""The candidate-detection heuristic and contact sheet — all offline.

The models themselves (whisper, scenedetect, mediapipe) are not exercised here;
what is tested is the logic that decides what counts as an event, which is where
the experiment's meaning actually lives.
"""

import pytest

from vedit import events as ev


def shots(*spans):
    return [ev.Shot(index=i, start=s, end=e) for i, (s, e) in enumerate(spans)]


def test_finds_a_short_faceless_shot_between_two_faces():
    s = shots((0, 5), (5, 6.5), (6.5, 12))
    found = ev.find_candidates(s, [True, False, True])
    assert [x.index for x in found] == [1]


def test_rejects_a_long_faceless_shot():
    """Longer than 3s is a scene, not a meme insert."""
    s = shots((0, 5), (5, 9), (9, 14))
    assert ev.find_candidates(s, [True, False, True]) == []


def test_rejects_a_short_shot_that_has_a_face():
    s = shots((0, 5), (5, 6.5), (6.5, 12))
    assert ev.find_candidates(s, [True, True, True]) == []


@pytest.mark.parametrize("neighbours", [(False, True), (True, False), (False, False)])
def test_requires_a_face_on_both_sides(neighbours):
    s = shots((0, 5), (5, 6.5), (6.5, 12))
    before, after = neighbours
    assert ev.find_candidates(s, [before, False, after]) == []


def test_first_and_last_shots_can_never_qualify():
    """There is no shot on one side, so the cut-away-and-back pattern is unprovable."""
    s = shots((0, 1.0), (1.0, 6), (6, 7.0))
    assert ev.find_candidates(s, [False, True, False]) == []


def test_boundary_duration_is_exclusive():
    s = shots((0, 5), (5, 8), (8, 12))          # exactly 3.0s
    assert ev.find_candidates(s, [True, False, True]) == []
    s = shots((0, 5), (5, 7.99), (7.99, 12))    # just under
    assert len(ev.find_candidates(s, [True, False, True])) == 1


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        ev.find_candidates(shots((0, 1), (1, 2)), [True])


def test_multiple_candidates_in_one_video():
    s = shots((0, 4), (4, 5), (5, 9), (9, 10), (10, 14))
    found = ev.find_candidates(s, [True, False, True, False, True])
    assert [x.index for x in found] == [1, 3]


# --- face sampling ----------------------------------------------------------


def test_sample_times_cover_every_shot_midpoint():
    """A sub-half-second shot gets no 2fps sample; without midpoints it would
    look faceless purely for lack of looking."""
    s = shots((0, 0.4), (0.4, 0.7), (0.7, 3.0))
    times = ev.sample_times(s, fps=2)
    for shot in s:
        assert any(shot.start <= t < shot.end for t in times), f"shot {shot.index} unsampled"


def test_sample_times_are_sorted_and_unique():
    times = ev.sample_times(shots((0, 2), (2, 4)), fps=2)
    assert times == sorted(times)
    assert len(times) == len(set(times))


def test_shots_with_face_folds_samples_into_shots():
    s = shots((0, 2), (2, 4), (4, 6))
    samples = [(0.5, True), (2.5, False), (3.5, False), (4.5, True)]
    assert ev.shots_with_face(s, samples) == [True, False, True]


def test_a_single_positive_sample_marks_the_shot():
    s = shots((0, 2))
    assert ev.shots_with_face(s, [(0.1, False), (1.0, True), (1.5, False)]) == [True]


def test_samples_outside_every_shot_are_ignored():
    assert ev.shots_with_face(shots((0, 2)), [(99.0, True)]) == [False]


# --- transcript -------------------------------------------------------------


def words(*pairs):
    return [ev.Word(start=s, end=s + 0.3, text=t) for s, t in pairs]


def test_transcript_window_takes_the_preceding_ten_seconds():
    w = words((0.0, "way"), (1.0, "before"), (12.0, "hello"), (14.0, "there"))
    assert ev.transcript_window(w, until=15.0, window=10.0) == "hello there"


def test_transcript_window_excludes_words_at_or_after_the_cut():
    w = words((9.0, "before"), (10.0, "at"), (11.0, "after"))
    assert ev.transcript_window(w, until=10.0, window=10.0) == "before"


def test_transcript_window_is_empty_when_silent():
    assert ev.transcript_window(words((0.0, "old")), until=100.0) == ""


# --- sampling across videos -------------------------------------------------


def test_sample_evenly_round_robins_across_videos():
    by_video = {"a": [1, 2, 3, 4, 5], "b": [10, 20], "c": [100]}
    taken = ev.sample_evenly(by_video, cap=5)
    assert sum(len(v) for v in taken.values()) == 5
    # One busy video must not crowd out the others.
    assert taken["b"] == [10, 20]
    assert taken["c"] == [100]


def test_sample_evenly_returns_everything_under_the_cap():
    by_video = {"a": [1, 2], "b": [3]}
    assert ev.sample_evenly(by_video, cap=80) == {"a": [1, 2], "b": [3]}


def test_sample_evenly_respects_the_cap_exactly():
    by_video = {k: list(range(50)) for k in "abc"}
    taken = ev.sample_evenly(by_video, cap=80)
    assert sum(len(v) for v in taken.values()) == 80


def test_sample_evenly_with_zero_cap():
    assert ev.sample_evenly({"a": [1, 2]}, cap=0) == {"a": []}


def test_sample_evenly_handles_empty_videos():
    assert ev.sample_evenly({"a": [], "b": [1]}, cap=10) == {"a": [], "b": [1]}


# --- contact sheet ----------------------------------------------------------


def make_event(video_id="vid00000001", start=61.5, transcript="so anyway I said"):
    return ev.Event(
        video_id=video_id,
        title="A Video",
        shot_index=3,
        start=start,
        end=start + 1.2,
        transcript=transcript,
        clip_name=ev.clip_name(video_id, start),
        clip_url=f"https://huggingface.co/datasets/x/resolve/main/clips/{ev.clip_name(video_id, start)}",
    )


def test_contact_sheet_has_a_row_per_event():
    html = ev.render_contact_sheet([make_event("a0000000001"), make_event("b0000000002")], "x/y")
    assert html.count("<video") == 2
    assert "a0000000001" in html and "b0000000002" in html


def test_contact_sheet_shows_timestamp_title_and_transcript():
    html = ev.render_contact_sheet([make_event(start=61.5)], "x/y")
    assert "1:01" in html
    assert "A Video" in html
    assert "so anyway I said" in html


def test_contact_sheet_escapes_html_in_untrusted_text():
    """Titles and transcripts come from YouTube; they must not inject markup."""
    event = make_event(transcript="<script>alert(1)</script>")
    event.title = "<img src=x onerror=y>"
    html = ev.render_contact_sheet([event], "x/y")
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html
    assert "<img src=x" not in html


def test_contact_sheet_notes_when_there_was_no_speech():
    html = ev.render_contact_sheet([make_event(transcript="")], "x/y")
    assert "no speech" in html


def test_clip_names_are_unique_per_timestamp_and_sort_chronologically():
    a = ev.clip_name("vid00000001", 5.0)
    b = ev.clip_name("vid00000001", 61.5)
    assert a != b
    assert sorted([b, a]) == [a, b]


# --- import hygiene ---------------------------------------------------------


def test_importing_events_pulls_in_no_heavy_dependency():
    """The offline suite must run without faster-whisper/mediapipe installed."""
    import sys
    for module in ("faster_whisper", "mediapipe", "scenedetect", "torch", "cv2"):
        assert module not in sys.modules, f"{module} was imported at module scope"


def test_heavy_entry_points_fail_with_an_actionable_message(monkeypatch, tmp_path):
    import builtins
    real_import = builtins.__import__

    def block(name, *args, **kwargs):
        if name in ("faster_whisper", "scenedetect", "mediapipe", "cv2"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block)
    with pytest.raises(ev.EventsError, match="pip install"):
        ev.transcribe(tmp_path / "x.mp4")
    with pytest.raises(ev.EventsError, match="pip install"):
        ev.detect_shots(tmp_path / "x.mp4")
