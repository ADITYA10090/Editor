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
    """Why entries were dropped in the cheap flat pass.

    Deliberately says nothing about dates: flat enumeration almost never carries
    upload_date, so any age claim at this stage would be fiction.
    """

    total: int = 0
    kept: int = 0
    no_duration: int = 0
    bad_duration: int = 0
    live: int = 0

    def summary(self) -> str:
        return (
            f"{self.kept}/{self.total} kept "
            f"(dropped: {self.bad_duration} duration, {self.live} live, "
            f"{self.no_duration} missing duration; age not checked yet)"
        )


@dataclass
class DateStats:
    """What the real date check actually did — or that it did not run."""

    checked: int = 0
    kept: int = 0
    too_old: int = 0
    unknown_kept: int = 0
    errors: int = 0
    skipped: bool = False

    def summary(self) -> str:
        if self.skipped:
            return (
                f"age filter NOT APPLIED (--skip-date-check) — the {MAX_AGE_YEARS}-year "
                "cutoff did not run and nothing was excluded for being old"
            )
        parts = [
            f"age checked on {self.checked} candidate(s): {self.kept} within "
            f"{MAX_AGE_YEARS}y, {self.too_old} too old"
        ]
        if self.unknown_kept:
            parts.append(f"{self.unknown_kept} kept with no date available")
        if self.errors:
            parts.append(f"{self.errors} lookup error(s)")
        return ", ".join(parts)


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


def _cutoff_date(today: date, max_age_years: int) -> date:
    return date(today.year - max_age_years, today.month, min(today.day, 28))


def filter_entries(
    entries: Iterable[Dict],
    today: Optional[date] = None,
    min_duration: float = MIN_DURATION,
    max_duration: float = MAX_DURATION,
) -> tuple:
    """The cheap flat pass: duration and live status only. Returns (kept, stats).

    Age is NOT checked here. Flat enumeration omits upload_date, so filtering on
    it at this stage silently does nothing — which is exactly what it did, while
    reporting hundreds of videos as "kept with unknown date" and implying a
    cutoff had been applied. The real check is `take_recent`, after ranking,
    where it costs a bounded number of per-video lookups.
    """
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

        kept.append(entry)

    stats.kept = len(kept)
    return kept, stats


def rank(entries: Sequence[Dict]) -> List[Dict]:
    """Most-viewed first. Missing view_count sorts last rather than crashing."""
    return sorted(
        entries,
        key=lambda e: (e.get("view_count") or 0, e.get("id") or ""),
        reverse=True,
    )


def rank_and_take(entries: Sequence[Dict], top_n: int) -> List[Dict]:
    return rank(entries)[:top_n]


def fetch_upload_date(video_id: str) -> Optional[date]:
    """Resolve one video's real upload date with a non-flat lookup."""
    import yt_dlp

    opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(watch_url(video_id), download=False)
    if not info:
        return None
    return _parse_upload_date(info.get("upload_date") or info.get("timestamp"))


def take_recent(
    ranked: Sequence[Dict],
    top_n: int,
    today: Optional[date] = None,
    max_age_years: int = MAX_AGE_YEARS,
    date_fetcher=fetch_upload_date,
) -> tuple:
    """Walk the ranked list resolving real dates until `top_n` pass the cutoff.

    Bounded work: it stops as soon as it has enough, so the cost is top_n plus
    however many recent-but-too-old videos it steps over — not the whole channel.
    Filtering after ranking rather than before is what keeps it affordable.
    """
    today = today or datetime.now(timezone.utc).date()
    cutoff = _cutoff_date(today, max_age_years)

    chosen: List[Dict] = []
    stats = DateStats()

    for entry in ranked:
        if len(chosen) >= top_n:
            break
        stats.checked += 1

        try:
            uploaded = date_fetcher(entry["id"])
        except Exception as exc:
            # A lookup failure must not silently drop a video that may be fine.
            log.debug("%s: date lookup failed — %s", entry.get("id"), exc)
            stats.errors += 1
            stats.unknown_kept += 1
            chosen.append(entry)
            continue

        if uploaded is None:
            stats.unknown_kept += 1
            chosen.append(entry)
            continue

        entry["upload_date"] = uploaded.strftime("%Y%m%d")
        if uploaded < cutoff:
            stats.too_old += 1
            continue

        stats.kept += 1
        chosen.append(entry)

    return chosen, stats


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
    date_check_applied: bool = True,
) -> Dict:
    return {
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "top_per_channel": top_n,
        "filters": {
            "min_duration": MIN_DURATION,
            "max_duration": MAX_DURATION,
            # Recorded honestly: null when the check was skipped, so a consumer
            # cannot mistake an unfiltered selection for a filtered one.
            "max_age_years": MAX_AGE_YEARS if date_check_applied else None,
            "age_filter_applied": date_check_applied,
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
    date_fetcher=fetch_upload_date,
    skip_date_check: bool = False,
) -> Dict:
    """Enumerate, filter, rank and age-check every channel.

    A failing channel is skipped rather than sinking the run.
    """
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
        ranked = rank(kept)

        if skip_date_check:
            chosen = ranked[:top_n]
            date_stats = DateStats(skipped=True)
        else:
            chosen, date_stats = take_recent(ranked, top_n, date_fetcher=date_fetcher)

        log.info("%s: %s", channel, stats.summary())
        log.info("%s: %s -> %d selected", channel, date_stats.summary(), len(chosen))
        by_channel[channel] = chosen

    videos_txt = root / "videos.txt"
    videos_txt.write_text(render_videos_txt(by_channel), encoding="utf-8")

    selection = build_selection(by_channel, top_n, date_check_applied=not skip_date_check)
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
    parser.add_argument(
        "--skip-date-check",
        action="store_true",
        help="skip the per-video upload-date lookup. Faster, but the "
             f"{MAX_AGE_YEARS}-year cutoff then does not run at all.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        channels = parse_channels_file(args.channels_file)
    except SelectError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    selection = select(
        channels, top_n=args.top, root=args.root, skip_date_check=args.skip_date_check
    )

    total = sum(c["count"] for c in selection["channels"])
    empty = [c["channel"] for c in selection["channels"] if c["count"] == 0]
    print(f"\nselected {total} video(s) across {len(selection['channels'])} channel(s)")
    if args.skip_date_check:
        print(f"  NOTE: the {MAX_AGE_YEARS}-year age filter was NOT applied "
              "(--skip-date-check); this selection may include old videos")
    for channel in empty:
        print(f"  warning: {channel} contributed nothing")
    print(f"wrote {Path(args.root) / 'videos.txt'} and {Path(args.root) / 'selection.json'}")
    return 0 if total else 1


if __name__ == "__main__":
    raise SystemExit(main())
