"""Signal-check experiment: do "meme cutaway" shots look findable mechanically?

    python -m vedit.events --hf-repo aksklhere/vedit-raw-cache \\
                           --out-repo aksklhere/vedit-experiment [--limit-videos N]

The hypothesis under test: in this genre a meme insert is a *short* shot with
*no face*, sandwiched between two shots that *do* have a face — the creator cuts
away from themselves to a reaction image, then back. This module finds those,
cuts a clip per candidate, and builds a contact sheet so a human can eyeball
whether the heuristic actually caught anything. Nothing here decides edits; it
only produces evidence.

Kaggle-only: it needs the HF cache plus faster-whisper, PySceneDetect and
MediaPipe. Every heavy import is local to the function that needs it, so
importing this module (and running the offline test suite) stays cheap.
"""

import argparse
import html
import json
import logging
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import hfcache

log = logging.getLogger("vedit.events")

OUT_DATASET = "aksklhere/vedit-experiment"
MAX_SHOT_SECONDS = 3.0     # a meme insert is brief
CLIP_SECONDS = 3.0         # clip cut around each candidate
TRANSCRIPT_WINDOW = 10.0   # seconds of speech leading into the cut
FACE_SAMPLE_FPS = 2
EVENT_CAP = 80
WHISPER_MODEL = "large-v3"
WHISPER_COMPUTE = "int8"
DECODE_PROBE_FRAMES = 5    # enough to tell "decodes" from "does not"


class EventsError(RuntimeError):
    pass


@dataclass
class Shot:
    index: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def midpoint(self) -> float:
        return (self.start + self.end) / 2.0


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Event:
    video_id: str
    title: str
    shot_index: int
    start: float
    end: float
    transcript: str
    clip_name: str
    clip_url: Optional[str] = None

    @property
    def midpoint(self) -> float:
        return (self.start + self.end) / 2.0


# --- pure logic (tested offline) --------------------------------------------


def find_candidates(
    shots: Sequence[Shot],
    has_face: Sequence[bool],
    max_duration: float = MAX_SHOT_SECONDS,
) -> List[Shot]:
    """Short, faceless shots with a face on both sides.

    The first and last shots can never qualify — they have no shot on one side,
    so the "cut away and come back" pattern cannot be established.
    """
    if len(shots) != len(has_face):
        raise ValueError("shots and has_face must be the same length")

    found: List[Shot] = []
    for i in range(1, len(shots) - 1):
        shot = shots[i]
        if shot.duration >= max_duration:
            continue
        if has_face[i]:
            continue
        if not (has_face[i - 1] and has_face[i + 1]):
            continue
        found.append(shot)
    return found


def transcript_window(
    words: Sequence[Word],
    until: float,
    window: float = TRANSCRIPT_WINDOW,
) -> str:
    """The speech in the `window` seconds immediately before `until`."""
    start = until - window
    chosen = [w.text.strip() for w in words if start <= w.start < until and w.text.strip()]
    return " ".join(chosen)


def sample_evenly(by_video: Dict[str, List], cap: int = EVENT_CAP) -> Dict[str, List]:
    """Round-robin across videos up to `cap`, so one busy video can't crowd out the rest."""
    if cap <= 0:
        return {key: [] for key in by_video}

    taken: Dict[str, List] = {key: [] for key in by_video}
    total = 0
    depth = 0
    longest = max((len(v) for v in by_video.values()), default=0)

    while total < cap and depth < longest:
        for key, items in by_video.items():
            if depth < len(items):
                taken[key].append(items[depth])
                total += 1
                if total >= cap:
                    break
        depth += 1
    return taken


def shots_with_face(
    shots: Sequence[Shot],
    samples: Sequence[Tuple[float, bool]],
) -> List[bool]:
    """Fold per-timestamp face detections into a per-shot boolean."""
    result = [False] * len(shots)
    for time, detected in samples:
        if not detected:
            continue
        for i, shot in enumerate(shots):
            if shot.start <= time < shot.end:
                result[i] = True
                break
    return result


def sample_times(shots: Sequence[Shot], fps: int = FACE_SAMPLE_FPS) -> List[float]:
    """A 2fps grid, plus every shot's midpoint.

    The midpoints matter: a shot shorter than 1/fps can otherwise contain no
    sample at all, and would then look faceless purely for lack of looking —
    which is exactly the pattern this experiment counts as a candidate.
    """
    if not shots:
        return []
    end = max(shot.end for shot in shots)
    step = 1.0 / fps
    times = []
    t = 0.0
    while t < end:
        times.append(round(t, 3))
        t += step
    times.extend(round(shot.midpoint, 3) for shot in shots)
    return sorted(set(times))


def clip_name(video_id: str, start: float) -> str:
    return f"{video_id}_{int(round(start * 1000)):09d}.mp4"


def render_contact_sheet(events: Sequence[Event], out_repo: str) -> str:
    """One row per candidate: the clip, where it came from, and the run-up speech."""
    def timestamp(seconds: float) -> str:
        total = int(seconds)
        return f"{total // 60}:{total % 60:02d}"

    rows = []
    for event in events:
        src = event.clip_url or f"clips/{event.clip_name}"
        transcript = html.escape(event.transcript) or "<em>(no speech in the preceding 10s)</em>"
        rows.append(f"""
    <tr>
      <td class="clip"><video src="{html.escape(src)}" controls preload="none"></video></td>
      <td class="meta">
        <div class="title">{html.escape(event.title or event.video_id)}</div>
        <div class="mono">{html.escape(event.video_id)} @ {timestamp(event.start)}</div>
        <div class="mono dim">shot {event.shot_index} &middot; {event.end - event.start:.2f}s</div>
      </td>
      <td class="transcript">{transcript}</td>
    </tr>""")

    videos = len({e.video_id for e in events})
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>vedit signal check</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 14px/1.5 system-ui, -apple-system, sans-serif; margin: 0; padding: 24px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .lede {{ color: #6b7280; margin: 0 0 20px; max-width: 60ch; }}
  table {{ border-collapse: collapse; width: 100%; }}
  td {{ border-top: 1px solid #8883; padding: 12px 10px; vertical-align: top; }}
  .clip {{ width: 260px; }}
  video {{ width: 240px; border-radius: 6px; background: #0002; }}
  .meta {{ width: 240px; }}
  .title {{ font-weight: 600; margin-bottom: 4px; }}
  .mono {{ font-family: ui-monospace, monospace; font-size: 12px; }}
  .dim {{ color: #6b7280; }}
  .transcript {{ color: #374151; }}
  @media (prefers-color-scheme: dark) {{ .transcript {{ color: #d1d5db; }} }}
</style>
</head>
<body>
<h1>vedit signal check</h1>
<p class="lede">
  {len(events)} candidate cutaways across {videos} video(s): shots under
  {MAX_SHOT_SECONDS:g}s with no face detected, between two shots that have one.
  The transcript column is the {TRANSCRIPT_WINDOW:g}s of speech leading in.
  Source: <code>{html.escape(out_repo)}</code>.
</p>
<table>{"".join(rows)}
</table>
</body>
</html>
"""


# --- heavy wrappers (Kaggle only) -------------------------------------------


def transcribe(path: Path) -> List[Word]:
    """Word-level transcript via faster-whisper."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise EventsError(
            "faster-whisper is not installed — pip install 'vedit[events]'"
        ) from exc

    model = WhisperModel(WHISPER_MODEL, compute_type=WHISPER_COMPUTE)
    segments, _ = model.transcribe(str(path), word_timestamps=True)

    words: List[Word] = []
    for segment in segments:
        for word in (segment.words or []):
            words.append(Word(start=word.start, end=word.end, text=word.word))
    return words


def detect_shots(path: Path) -> List[Shot]:
    """Shot boundaries via PySceneDetect."""
    try:
        from scenedetect import detect, ContentDetector
    except ImportError as exc:
        raise EventsError(
            "scenedetect is not installed — pip install 'vedit[events]'"
        ) from exc

    scenes = detect(str(path), ContentDetector())
    return [
        Shot(index=i, start=start.get_seconds(), end=end.get_seconds())
        for i, (start, end) in enumerate(scenes)
    ]


def detect_faces(path: Path, times: Sequence[float]) -> List[Tuple[float, bool]]:
    """MediaPipe face detection at the given timestamps."""
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise EventsError(
            "mediapipe/opencv are not installed — pip install 'vedit[events]'"
        ) from exc

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise EventsError(f"could not open {path}")

    samples: List[Tuple[float, bool]] = []
    detector = mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.5
    )
    try:
        for time in times:
            capture.set(cv2.CAP_PROP_POS_MSEC, time * 1000.0)
            ok, frame = capture.read()
            if not ok:
                continue
            result = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            samples.append((time, bool(result.detections)))
    finally:
        detector.close()
        capture.release()
    return samples


def read_frame_count(path: Path, max_frames: int = DECODE_PROBE_FRAMES) -> int:
    """How many frames OpenCV can actually read from the front of the file.

    Deliberately OpenCV and not ffmpeg: PySceneDetect and the face pass both go
    through cv2, and cv2's bundled decoder is the thing that fails on AV1. ffmpeg
    on the same machine often decodes AV1 fine (libdav1d), so probing with it
    would give a false pass and we would be right back to silent zero-shot runs.
    """
    try:
        import cv2
    except ImportError as exc:
        raise EventsError(
            "opencv is not installed — pip install 'vedit[events]'"
        ) from exc

    capture = cv2.VideoCapture(str(path))
    read = 0
    try:
        for _ in range(max_frames):
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            read += 1
    finally:
        capture.release()
    return read


def ensure_decodable(path: Path, workdir: Path) -> Path:
    """Guarantee OpenCV can read this file, transcoding to H.264 if it cannot.

    Raises rather than returning an unreadable file: a video that decodes to
    nothing yields zero shots, and a zero-shot run must never be mistaken for
    "the heuristic found nothing".
    """
    from .media import probe_video_codec, transcode

    codec = probe_video_codec(path)
    if read_frame_count(path) > 0:
        return path

    log.warning(
        "%s: OpenCV cannot decode %s — transcoding to H.264 before analysis",
        path.name, codec or "unknown codec",
    )
    dest = workdir / f"{path.stem}.h264.mp4"
    try:
        transcode(path, dest)
    except Exception as exc:
        raise EventsError(
            f"cannot decode {codec or 'unknown codec'} — no frames read, "
            f"and transcoding to H.264 failed: {exc}"
        ) from exc

    if read_frame_count(dest) == 0:
        raise EventsError(
            f"cannot decode {codec or 'unknown codec'} — no frames read, "
            "even after transcoding to H.264"
        )
    return dest


def cut_clip(src: Path, dest: Path, center: float, seconds: float = CLIP_SECONDS) -> Path:
    """A `seconds`-long mp4 centred on `center`."""
    start = max(0.0, center - seconds / 2.0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}",
        "-i", str(src),
        "-t", f"{seconds:.3f}",
        "-c:v", "libx264", "-crf", "26", "-preset", "veryfast",
        "-c:a", "aac", "-b:a", "96k",
        "-movflags", "+faststart",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-10:])
        raise EventsError(f"ffmpeg failed cutting {dest.name}:\n{tail}")
    return dest


# --- orchestration ----------------------------------------------------------


def probe_video_codec_safe(path: Path) -> str:
    """Codec name for an error message; never raises out of an error path."""
    try:
        from .media import probe_video_codec

        return probe_video_codec(path) or "unknown"
    except Exception:
        return "unknown"


def analyse_video(path: Path, video_id: str, title: str, workdir: Path) -> List[Event]:
    """Everything model-shaped for one video, in one place."""
    from .media import probe_duration

    path = ensure_decodable(path, workdir)

    shots = detect_shots(path)
    log.info("%s: %d shots", video_id, len(shots))

    if not shots:
        # A real video always has at least one shot. Zero means the decoder
        # produced nothing, which is a failure to report — not an empty result.
        duration = probe_duration(path)
        raise EventsError(
            f"0 shots from a {duration:.0f}s video — the decoder returned nothing "
            f"(codec {probe_video_codec_safe(path)}); this is a decode failure, not a result"
        )

    if len(shots) < 3:
        # Genuinely too few shots for a cutaway to sit between two others.
        return []

    samples = detect_faces(path, sample_times(shots))
    has_face = shots_with_face(shots, samples)
    candidates = find_candidates(shots, has_face)
    log.info("%s: %d candidate(s)", video_id, len(candidates))
    if not candidates:
        return []

    words = transcribe(path)
    return [
        Event(
            video_id=video_id,
            title=title,
            shot_index=shot.index,
            start=shot.start,
            end=shot.end,
            transcript=transcript_window(words, shot.start),
            clip_name=clip_name(video_id, shot.start),
        )
        for shot in candidates
    ]


def run(
    hf_repo: str = hfcache.DATASET,
    out_repo: str = OUT_DATASET,
    limit_videos: Optional[int] = None,
    cap: int = EVENT_CAP,
    token: Optional[str] = None,
    root=None,
) -> Dict:
    from huggingface_hub import HfApi, hf_hub_download

    token = token or hfcache.hf_token(root)
    if not token:
        raise EventsError("HF_TOKEN is not set — export it or put it in .env")

    api = HfApi(token=token)
    api.create_repo(out_repo, repo_type="dataset", exist_ok=True)

    files = [f for f in api.list_repo_files(hf_repo, repo_type="dataset") if f.endswith(".mp4")]
    if limit_videos:
        files = files[:limit_videos]
    if not files:
        raise EventsError(f"no .mp4 files in {hf_repo} — run `python -m vedit.fetch` first")
    log.info("analysing %d video(s) from %s", len(files), hf_repo)

    by_video: Dict[str, List[Event]] = {}
    failures: Dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="vedit-events-") as tmp:
        workdir = Path(tmp)
        for name in files:
            video_id = Path(name).stem
            try:
                local = Path(hf_hub_download(
                    hf_repo, name, repo_type="dataset", token=token, local_dir=str(workdir)
                ))
                by_video[video_id] = analyse_video(local, video_id, video_id, workdir)
                local.unlink(missing_ok=True)
            except Exception as exc:  # one bad video must not end the run
                log.warning("%s: FAILED — %s", video_id, exc)
                failures[video_id] = str(exc)
                by_video[video_id] = []

        analysed = len(files) - len(failures)
        if failures:
            log.warning("%d of %d video(s) failed to analyse", len(failures), len(files))

        chosen = sample_evenly(by_video, cap)
        events = [e for items in chosen.values() for e in items]
        events.sort(key=lambda e: (e.video_id, e.start))
        log.info("%d event(s) after sampling to a cap of %d", len(events), cap)

        if not events:
            # Distinguish "the heuristic ran and found nothing" from "the
            # heuristic never ran". Only the first is a result about the signal.
            if analysed == 0:
                detail = "; ".join(f"{k}: {v}" for k, v in failures.items())
                raise EventsError(
                    f"no video could be analysed — {len(failures)} of {len(files)} failed. "
                    f"This is NOT a 'no signal' result; the heuristic never ran. {detail}"
                )
            if failures:
                detail = "; ".join(f"{k}: {v}" for k, v in failures.items())
                raise EventsError(
                    f"no candidate events found across the {analysed} video(s) that "
                    f"analysed, but {len(failures)} failed and were never examined. "
                    f"Fix those before reading this as a 'no signal' result. {detail}"
                )
            raise EventsError(
                f"no candidate events found — the heuristic ran on all {analysed} "
                "video(s) and caught nothing. This is a result about the signal."
            )

        clips_dir = workdir / "clips"
        uploaded: List[Event] = []
        for event in events:
            try:
                source = Path(hf_hub_download(
                    hf_repo, f"{event.video_id}.mp4", repo_type="dataset",
                    token=token, local_dir=str(workdir),
                ))
                cut_clip(source, clips_dir / event.clip_name, event.midpoint)
                event.clip_url = (
                    f"https://huggingface.co/datasets/{out_repo}"
                    f"/resolve/main/clips/{event.clip_name}"
                )
                uploaded.append(event)
            except Exception as exc:
                log.warning("%s @ %.2f: clip failed — %s", event.video_id, event.start, exc)

        if not uploaded:
            raise EventsError("every clip failed to cut")

        sheet = workdir / "contact_sheet.html"
        sheet.write_text(render_contact_sheet(uploaded, out_repo), encoding="utf-8")
        (workdir / "events.json").write_text(
            json.dumps(
                [
                    {
                        "video_id": e.video_id, "start": e.start, "end": e.end,
                        "shot_index": e.shot_index, "clip": f"clips/{e.clip_name}",
                        "transcript": e.transcript,
                    }
                    for e in uploaded
                ],
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        log.info("uploading %d clip(s) and the contact sheet", len(uploaded))
        api.upload_folder(
            folder_path=str(clips_dir),
            path_in_repo="clips",
            repo_id=out_repo,
            repo_type="dataset",
            commit_message="signal check: candidate clips",
        )
        for name in ("contact_sheet.html", "events.json"):
            api.upload_file(
                path_or_fileobj=str(workdir / name),
                path_in_repo=name,
                repo_id=out_repo,
                repo_type="dataset",
                commit_message=f"signal check: {name}",
            )

    return {
        "events": len(uploaded),
        "videos": len([v for v in by_video.values() if v]),
        "analysed": analysed,
        "failed": failures,
        "dataset_url": f"https://huggingface.co/datasets/{out_repo}",
        "contact_sheet_url": (
            f"https://huggingface.co/datasets/{out_repo}/resolve/main/contact_sheet.html"
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-repo", default=hfcache.DATASET)
    parser.add_argument("--out-repo", default=OUT_DATASET)
    parser.add_argument("--limit-videos", type=int, default=None)
    parser.add_argument("--cap", type=int, default=EVENT_CAP)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        result = run(
            hf_repo=args.hf_repo,
            out_repo=args.out_repo,
            limit_videos=args.limit_videos,
            cap=args.cap,
        )
    except EventsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"\n{result['events']} event(s) from {result['videos']} video(s)")
    if result.get("failed"):
        print(f"WARNING: {len(result['failed'])} video(s) failed to analyse and were "
              "not examined — the counts above are not over the full input:")
        for video_id, error in result["failed"].items():
            print(f"  {video_id}: {error}")
    print(f"dataset:       {result['dataset_url']}")
    print(f"contact sheet: {result['contact_sheet_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
