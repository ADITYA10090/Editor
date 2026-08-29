"""Ingest stage: download a source video and record it in the manifest."""

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from . import db
from .media import probe_duration, sha256_file

# Worst video that is still >=480p, plus best audio.
FORMAT_SELECTOR = "bestvideo[height>=480][height<=720]+bestaudio/best[height>=480]"

_VIDEO_ID_RE = re.compile(r"[0-9A-Za-z_-]{11}")


@dataclass
class IngestResult:
    video_id: str
    duration_seconds: Optional[float]
    sha256: Optional[str]
    local_path: str
    already_ingested: bool


def raw_path(video_id: str) -> Path:
    return db.store_root() / "raw" / f"{video_id}.mp4"


def lookup(conn: sqlite3.Connection, video_id: str) -> Optional[sqlite3.Row]:
    cur = conn.execute("SELECT * FROM manifest WHERE video_id = ?", (video_id,))
    return cur.fetchone()


def video_id_from_url(url: str) -> Optional[str]:
    """Pull the video id straight out of a YouTube URL, or None if it isn't one.

    Worth the special case: it lets an already-ingested video short-circuit
    without touching the network at all.
    """
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.").removeprefix("m.")

    if host in ("youtu.be",):
        candidate = parsed.path.lstrip("/").split("/")[0]
        return candidate if _VIDEO_ID_RE.fullmatch(candidate) else None

    if host in ("youtube.com", "music.youtube.com"):
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [""])[0]
            return candidate if _VIDEO_ID_RE.fullmatch(candidate) else None
        parts = parsed.path.strip("/").split("/")
        if len(parts) >= 2 and parts[0] in ("shorts", "embed", "v", "live"):
            return parts[1] if _VIDEO_ID_RE.fullmatch(parts[1]) else None

    return None


def probe_video_id(url: str) -> str:
    """Resolve a URL to its video id without downloading anything."""
    known = video_id_from_url(url)
    if known is not None:
        return known

    import yt_dlp

    opts = {"quiet": True, "no_warnings": True, "noprogress": True, "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if info is None or not info.get("id"):
        raise RuntimeError(f"could not resolve a video id for {url}")
    return info["id"]


def download(url: str, dest: Path) -> dict:
    """Download url to dest with the pipeline's format selector."""
    import yt_dlp

    dest.parent.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": FORMAT_SELECTOR,
        "outtmpl": str(dest),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=True)


def ingest(conn: sqlite3.Connection, url: str) -> IngestResult:
    """Download a video and record it in the manifest. Idempotent per video_id."""
    video_id = probe_video_id(url)

    existing = lookup(conn, video_id)
    if existing is not None:
        return IngestResult(
            video_id=video_id,
            duration_seconds=existing["duration_seconds"],
            sha256=existing["sha256"],
            local_path=existing["local_path"],
            already_ingested=True,
        )

    dest = raw_path(video_id)
    info = download(url, dest)
    if not dest.exists():
        raise RuntimeError(f"download reported success but {dest} is missing")

    duration = probe_duration(dest)
    digest = sha256_file(dest)
    fmt = info.get("format_id") or info.get("format")

    conn.execute(
        """
        INSERT INTO manifest
            (video_id, url, format, duration_seconds, sha256, downloaded_at, local_path)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            video_id,
            url,
            fmt,
            duration,
            digest,
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            str(dest),
        ),
    )
    conn.commit()

    return IngestResult(
        video_id=video_id,
        duration_seconds=duration,
        sha256=digest,
        local_path=str(dest),
        already_ingested=False,
    )
