"""Pick source videos from channels: `python -m vedit.select --top N`.

Enumeration only — yt-dlp runs flat, so nothing is downloaded here. Runs where
YouTube is reachable (Kaggle, a laptop), never in a sandboxed agent session.

The filtering and ranking are pure functions over plain dicts so they can be
tested without a network.
"""

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

log = logging.getLogger("vedit.select")

DEFAULT_TOP = 40
MIN_DURATION = 360.0    # 6 minutes
MAX_DURATION = 1200.0   # 20 minutes
MAX_AGE_YEARS = 3

# Anything in this set means the entry is (or was) a livestream.
LIVE_STATUSES = {"is_live", "was_live", "is_upcoming", "post_live"}


class SelectError(RuntimeError):
    pass


@dataclass
class FilterStats:
    """Why entries were dropped — printed so a thin result is explainable."""

    total: int = 0
    kept: int = 0
    no_duration: int = 0
    bad_duration: int = 0
    live: int = 0
    too_old: int = 0
    unknown_date_kept: int = 0

    def summary(self) -> str:
        return (
            f"{self.kept}/{self.total} kept "
            f"(dropped: {self.bad_duration} duration, {self.live} live, "
            f"{self.too_old} older than {MAX_AGE_YEARS}y, "
            f"{self.no_duration} missing duration"
            f"; {self.unknown_date_kept} kept with unknown date)"
        )


def parse_channels(text: str) -> List[str]:
    """One channel URL per line; '#' comments, as in videos.txt."""
    urls: List[str] = []
    for raw in text.splitlines():
        if raw.lstrip().startswith("#"):
            continue
        line = raw
        for sep in (" #", "\t#"):
            idx = line.find(sep)
            if idx != -1:
                line = line[:idx]
        line = line.strip()
        if line:
            urls.append(line)
    return urls


def parse_channels_file(path) -> List[str]:
    path = Path(path)
    if not path.is_file():
        raise SelectError(f"no such file: {path}")
    urls = parse_channels(path.read_text(encoding="utf-8"))
    if not urls:
        raise SelectError(f"{path} lists no channels")
    return urls


def _parse_upload_date(value) -> Optional[date]:
    """yt-dlp gives YYYYMMDD; also accept an epoch timestamp."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit() and len(text) == 8:
        try:
            return datetime.strptime(text, "%Y%m%d").date()
        except ValueError:
            return None
    if text.isdigit():  # epoch seconds
        try:
            return datetime.fromtimestamp(int(text), tz=timezone.utc).date()
        except (ValueError, OSError, OverflowError):
            return None
    return None


def _is_live(entry: Dict) -> bool:
    if entry.get("live_status") in LIVE_STATUSES:
        return True
    # Older yt-dlp versions expose booleans instead of live_status.
    return bool(entry.get("is_live") or entry.get("was_live"))


def filter_entries(
    entries: Iterable[Dict],
    today: Optional[date] = None,
    min_duration: float = MIN_DURATION,
    max_duration: float = MAX_DURATION,
    max_age_years: int = MAX_AGE_YEARS,
) -> tuple:
    """Apply the selection rules. Returns (kept, stats).

    An entry with no upload_date is KEPT: flat enumeration often omits the
    date, and dropping those would silently discard most of a channel. The
    count is reported so a surprising result is traceable.
    """
    today = today or datetime.now(timezone.utc).date()
    cutoff = date(today.year - max_age_years, today.month, min(today.day, 28))

    kept: List[Dict] = []
    stats = FilterStats()

    for entry in entries:
        stats.total += 1

        duration = entry.get("duration")
        if duration is None:
            stats.no_duration += 1
            continue
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            stats.no_duration += 1
            continue
        if not (min_duration <= duration <= max_duration):
            stats.bad_duration += 1
            continue

        if _is_live(entry):
            stats.live += 1
            continue

        uploaded = _parse_upload_date(entry.get("upload_date") or entry.get("timestamp"))
        if uploaded is None:
            stats.unknown_date_kept += 1
        elif uploaded < cutoff:
            stats.too_old += 1
            continue

        kept.append(entry)

    stats.kept = len(kept)
    return kept, stats


def rank_and_take(entries: Sequence[Dict], top_n: int) -> List[Dict]:
    """Most-viewed first. Missing view_count sorts last rather than crashing."""
    ordered = sorted(
        entries,
        key=lambda e: (e.get("view_count") or 0, e.get("id") or ""),
        reverse=True,
    )
    return list(ordered[:top_n])


def watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def enumerate_channel(url: str) -> List[Dict]:
    """Flat-list a channel's videos. No media is downloaded."""
    import yt_dlp  # local: keeps `import vedit.select` cheap

    opts = {
        "extract_flat": "in_playlist",
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "ignoreerrors": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        raise SelectError(f"no data returned for {url}")

    entries = [e for e in (info.get("entries") or []) if e]
    # A channel URL can yield a playlist of playlists (Videos/Shorts/Live tabs).
    if entries and all(e.get("_type") == "playlist" for e in entries):
        flattened: List[Dict] = []
        for sub in entries:
            flattened.extend([e for e in (sub.get("entries") or []) if e])
        entries = flattened

    return entries


def render_videos_txt(by_channel: Dict[str, List[Dict]]) -> str:
    lines = [
        "# Generated by `python -m vedit.select` — do not hand-edit.",
        "# One YouTube URL per line; consumed by `python -m vedit.fetch`.",
        "",
    ]
    for channel, entries in by_channel.items():
        lines.append(f"# {channel} ({len(entries)} videos)")
        for entry in entries:
            lines.append(watch_url(entry["id"]))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_selection(
    by_channel: Dict[str, List[Dict]],
    top_n: int,
    generated_at: Optional[str] = None,
) -> Dict:
    return {
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "top_per_channel": top_n,
        "filters": {
            "min_duration": MIN_DURATION,
            "max_duration": MAX_DURATION,
            "max_age_years": MAX_AGE_YEARS,
        },
        "channels": [
            {
                "channel": channel,
                "count": len(entries),
                "videos": [
                    {
                        "video_id": e.get("id"),
                        "url": watch_url(e.get("id")),
                        "title": e.get("title"),
                        "duration": e.get("duration"),
                        "view_count": e.get("view_count"),
                        "upload_date": e.get("upload_date"),
                        "live_status": e.get("live_status"),
                    }
                    for e in entries
                ],
            }
            for channel, entries in by_channel.items()
        ],
    }


def select(
    channels: Sequence[str],
    top_n: int = DEFAULT_TOP,
    root=None,
    enumerator=enumerate_channel,
) -> Dict:
    """Enumerate, filter and rank every channel. A failing channel is skipped."""
    root = Path(root or ".")
    by_channel: Dict[str, List[Dict]] = {}

    for channel in channels:
        try:
            entries = enumerator(channel)
        except Exception as exc:  # one dead channel must not lose the others
            log.warning("%s: enumeration failed, skipping — %s", channel, exc)
            by_channel[channel] = []
            continue

        kept, stats = filter_entries(entries)
        chosen = rank_and_take(kept, top_n)
        log.info("%s: %s -> top %d", channel, stats.summary(), len(chosen))
        by_channel[channel] = chosen

    videos_txt = root / "videos.txt"
    videos_txt.write_text(render_videos_txt(by_channel), encoding="utf-8")

    selection = build_selection(by_channel, top_n)
    (root / "selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return selection


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=DEFAULT_TOP,
                        help=f"videos per channel (default {DEFAULT_TOP})")
    parser.add_argument("--channels-file", default="channels.txt")
    parser.add_argument("--root", default=".", help="where to write videos.txt/selection.json")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        channels = parse_channels_file(args.channels_file)
    except SelectError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    selection = select(channels, top_n=args.top, root=args.root)

    total = sum(c["count"] for c in selection["channels"])
    empty = [c["channel"] for c in selection["channels"] if c["count"] == 0]
    print(f"\nselected {total} video(s) across {len(selection['channels'])} channel(s)")
    for channel in empty:
        print(f"  warning: {channel} contributed nothing")
    print(f"wrote {Path(args.root) / 'videos.txt'} and {Path(args.root) / 'selection.json'}")
    return 0 if total else 1


if __name__ == "__main__":
    raise SystemExit(main())
