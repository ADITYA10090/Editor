"""Parsing of videos.txt — the source list the fetch workflow works from."""

from pathlib import Path
from typing import Dict, List

from .ingest import video_id_from_url


class VideoListError(RuntimeError):
    pass


def _strip_comment(line: str) -> str:
    """Drop comments without eating URL fragments.

    A '#' only starts a comment at the start of a line or after whitespace —
    otherwise `...?v=abc#t=30` would lose its fragment.
    """
    if line.lstrip().startswith("#"):
        return ""
    for sep in (" #", "\t#"):
        idx = line.find(sep)
        if idx != -1:
            line = line[:idx]
    return line.strip()


def parse_videos(text: str) -> List[Dict[str, str]]:
    """Parse videos.txt content into [{url, video_id}], deduplicated by video_id."""
    entries: List[Dict[str, str]] = []
    seen: Dict[str, int] = {}

    for lineno, raw in enumerate(text.splitlines(), start=1):
        url = _strip_comment(raw)
        if not url:
            continue

        video_id = video_id_from_url(url)
        if video_id is None:
            raise VideoListError(
                f"videos.txt line {lineno}: cannot extract a video id from {url!r}"
            )

        if video_id in seen:
            # A duplicate is a typo, not a reason to fetch twice.
            continue
        seen[video_id] = lineno
        entries.append({"url": url, "video_id": video_id})

    return entries


def parse_videos_file(path) -> List[Dict[str, str]]:
    path = Path(path)
    if not path.is_file():
        raise VideoListError(f"no such file: {path}")
    return parse_videos(path.read_text(encoding="utf-8"))
