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


# --- decode gating (the AV1 failure) ----------------------------------------


def test_format_selector_prefers_h264_before_any_fallback():
    """Codec, not just container: an mp4 can hold AV1, which OpenCV can't read."""
    from vedit.fetch import FORMAT_SELECTOR

    branches = FORMAT_SELECTOR.split("/")
    assert "vcodec^=avc1" in branches[0]
    assert "vcodec^=avc1" in branches[1]
    # The unconstrained branch must exist, and must be last.
    assert "vcodec" not in branches[-1]
    assert len(branches) == 3


def test_decodable_file_is_returned_unchanged(monkeypatch, tmp_path):
    src = tmp_path / "ok.mp4"
    src.write_bytes(b"x")
    monkeypatch.setattr(ev, "read_frame_count", lambda p, **k: 5)
    monkeypatch.setattr("vedit.media.probe_video_codec", lambda p: "h264")

    assert ev.ensure_decodable(src, tmp_path) == src


def test_undecodable_file_is_transcoded_then_used(monkeypatch, tmp_path):
    """An AV1-only video should still be analysable via the H.264 fallback."""
    src = tmp_path / "av1.mp4"
    src.write_bytes(b"x")
    transcoded = []

    def fake_transcode(s, d, crf=23):
        transcoded.append(d)
        d.write_bytes(b"h264")

    # Fails on the original, succeeds on the transcode.
    counts = iter([0, 5])
    monkeypatch.setattr(ev, "read_frame_count", lambda p, **k: next(counts))
    monkeypatch.setattr("vedit.media.probe_video_codec", lambda p: "av1")
    monkeypatch.setattr("vedit.media.transcode", fake_transcode)

    result = ev.ensure_decodable(src, tmp_path)
    assert result != src
    assert len(transcoded) == 1


def test_undecodable_after_transcode_raises_naming_the_codec(monkeypatch, tmp_path):
    src = tmp_path / "av1.mp4"
    src.write_bytes(b"x")
    monkeypatch.setattr(ev, "read_frame_count", lambda p, **k: 0)
    monkeypatch.setattr("vedit.media.probe_video_codec", lambda p: "av1")
    monkeypatch.setattr("vedit.media.transcode", lambda s, d, crf=23: d.write_bytes(b"x"))

    with pytest.raises(ev.EventsError, match="cannot decode av1"):
        ev.ensure_decodable(src, tmp_path)


def test_zero_shots_on_a_real_video_raises_rather_than_returning_empty(monkeypatch, tmp_path):
    """The exact AV1 bug: 0 shots was reported as 'no events' instead of a failure."""
    src = tmp_path / "v.mp4"
    src.write_bytes(b"x")
    monkeypatch.setattr(ev, "ensure_decodable", lambda p, w: p)
    monkeypatch.setattr(ev, "detect_shots", lambda p: [])
    monkeypatch.setattr("vedit.media.probe_duration", lambda p: 600.0)
    monkeypatch.setattr(ev, "probe_video_codec_safe", lambda p: "av1")

    with pytest.raises(ev.EventsError, match="decode failure, not a result"):
        ev.analyse_video(src, "vid00000001", "t", tmp_path)


def test_too_few_shots_is_still_a_legitimate_empty_result(monkeypatch, tmp_path):
    """One or two shots genuinely cannot contain a cutaway — not an error."""
    src = tmp_path / "v.mp4"
    src.write_bytes(b"x")
    monkeypatch.setattr(ev, "ensure_decodable", lambda p, w: p)
    monkeypatch.setattr(ev, "detect_shots", lambda p: [ev.Shot(0, 0, 10), ev.Shot(1, 10, 20)])

    assert ev.analyse_video(src, "vid00000001", "t", tmp_path) == []


def test_read_frame_count_stops_at_the_first_bad_frame(monkeypatch):
    class FakeCapture:
        def __init__(self, path): self.calls = 0
        def read(self):
            self.calls += 1
            return (True, object()) if self.calls <= 2 else (False, None)
        def release(self): pass

    monkeypatch.setitem(
        __import__("sys").modules, "cv2",
        type("m", (), {"VideoCapture": FakeCapture}),
    )
    assert ev.read_frame_count("x.mp4", max_frames=5) == 2


# --- run() must not report a decode failure as "no signal" ------------------


class _FakeApi:
    def __init__(self, files): self._files = files
    def create_repo(self, *a, **k): pass
    def list_repo_files(self, repo_id, repo_type=None): return self._files
    def upload_file(self, **k): pass
    def upload_folder(self, **k): pass


def _install_fake_hf(monkeypatch, tmp_path, files):
    import sys

    def fake_download(repo, name, repo_type=None, token=None, local_dir=None):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"video")
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", type("m", (), {
        "HfApi": lambda token=None: _FakeApi(files),
        "hf_hub_download": fake_download,
    }))


def test_all_videos_failing_is_reported_as_a_failure_not_no_signal(monkeypatch, tmp_path):
    """The regression: 3 AV1 videos decoded to nothing and it printed 'caught nothing'."""
    _install_fake_hf(monkeypatch, tmp_path, ["a.mp4", "b.mp4", "c.mp4"])

    def boom(path, video_id, title, workdir):
        raise ev.EventsError("cannot decode av1 — no frames read")

    monkeypatch.setattr(ev, "analyse_video", boom)

    with pytest.raises(ev.EventsError) as excinfo:
        ev.run(hf_repo="x/y", out_repo="x/z", token="tok")

    message = str(excinfo.value)
    assert "NOT a 'no signal' result" in message
    assert "the heuristic never ran" in message
    assert "cannot decode av1" in message


def test_partial_failure_is_flagged_rather_than_called_no_signal(monkeypatch, tmp_path):
    _install_fake_hf(monkeypatch, tmp_path, ["a.mp4", "b.mp4"])

    def half(path, video_id, title, workdir):
        if video_id == "a":
            raise ev.EventsError("cannot decode av1")
        return []

    monkeypatch.setattr(ev, "analyse_video", half)

    with pytest.raises(ev.EventsError, match="were never examined"):
        ev.run(hf_repo="x/y", out_repo="x/z", token="tok")


def test_genuine_no_signal_says_so_explicitly(monkeypatch, tmp_path):
    """When everything analysed cleanly and found nothing, that IS a result."""
    _install_fake_hf(monkeypatch, tmp_path, ["a.mp4", "b.mp4"])
    monkeypatch.setattr(ev, "analyse_video", lambda p, v, t, w: [])

    with pytest.raises(ev.EventsError) as excinfo:
        ev.run(hf_repo="x/y", out_repo="x/z", token="tok")

    message = str(excinfo.value)
    assert "ran on all 2 video(s)" in message
    assert "result about the signal" in message
