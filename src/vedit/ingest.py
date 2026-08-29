"""Ingest stage: bring a source video in and record it in the manifest.

Two entry points: `ingest_url` (yt-dlp) and `ingest_file` (a file already on
disk, for environments where the download has to happen elsewhere). Both funnel
into `_record`, so the container sniffing, hashing and manifest write are
identical whichever way the bytes arrived.
"""

import re
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from . import db
from .media import detect_extension, probe_duration, sha256_file

# Worst video that is still >=480p, plus best audio.
FORMAT_SELECTOR = "bestvideo[height>=480][height<=720]+bestaudio/best[height>=480]"

_VIDEO_ID_RE = re.compile(r"[0-9A-Za-z_-]{11}")


class IngestError(RuntimeError):
    pass


@dataclass
class IngestResult:
    video_id: str
    duration_seconds: Optional[float]
    sha256: Optional[str]
    local_path: str
    extension: Optional[str]
    already_ingested: bool


def raw_path(video_id: str, extension: str) -> Path:
    return db.store_root() / "raw" / f"{video_id}.{extension.lstrip('.')}"


def lookup(conn: sqlite3.Connection, video_id: str) -> Optional[sqlite3.Row]:
    cur = conn.execute("SELECT * FROM manifest WHERE video_id = ?", (video_id,))
    return cur.fetchone()


def _existing_result(row: sqlite3.Row) -> IngestResult:
    return IngestResult(
        video_id=row["video_id"],
        duration_seconds=row["duration_seconds"],
        sha256=row["sha256"],
        local_path=row["local_path"],
        extension=row["format"],
        already_ingested=True,
    )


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
        raise IngestError(f"could not resolve a video id for {url}")
    return info["id"]


def download(url: str, video_id: str) -> Path:
    """Download url into store/raw/, letting yt-dlp choose the container.

    Returns the path actually written — the extension is whatever the source
    turned out to be, never assumed.
    """
    import yt_dlp

    raw_dir = db.store_root() / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": FORMAT_SELECTOR,
        "outtmpl": str(raw_dir / f"{video_id}.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        produced = Path(ydl.prepare_filename(info))

    if produced.exists():
        return produced
    # A merge can land on a different extension than prepare_filename predicted.
    candidates = sorted(raw_dir.glob(f"{video_id}.*"))
    if not candidates:
        raise IngestError(f"yt-dlp reported success but wrote nothing for {video_id}")
    return candidates[0]


def _record(
    conn: sqlite3.Connection,
    video_id: str,
    source: str,
    staged: Path,
) -> IngestResult:
    """Sniff the container, move into place, hash, probe, and write the row."""
    extension = detect_extension(staged)
    dest = raw_path(video_id, extension)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if staged.resolve() != dest.resolve():
        shutil.move(str(staged), str(dest))

    duration = probe_duration(dest)
    digest = sha256_file(dest)

    conn.execute(
        """
        INSERT INTO manifest
            (video_id, url, format, duration_seconds, sha256, downloaded_at, local_path)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            video_id,
            source,
            extension,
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
        extension=extension,
        already_ingested=False,
    )


def ingest_url(conn: sqlite3.Connection, url: str) -> IngestResult:
    """Download a video via yt-dlp. Idempotent per video_id."""
    video_id = probe_video_id(url)

    existing = lookup(conn, video_id)
    if existing is not None:
        return _existing_result(existing)

    staged = download(url, video_id)
    return _record(conn, video_id, url, staged)


def ingest_file(
    conn: sqlite3.Connection,
    path: Path,
    video_id: str,
    source: Optional[str] = None,
) -> IngestResult:
    """Ingest a file already on disk, for when the download happened elsewhere.

    The file is copied into the store rather than moved, so the caller's copy
    survives; its extension is sniffed from the bytes, not from its name.
    """
    path = Path(path)
    if not path.is_file():
        raise IngestError(f"no such file: {path}")

    existing = lookup(conn, video_id)
    if existing is not None:
        return _existing_result(existing)

    staging = db.store_root() / "raw" / f"{video_id}.staging"
    staging.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, staging)
    try:
        return _record(conn, video_id, source or f"file://{path.resolve()}", staging)
    finally:
        if staging.exists():
            staging.unlink()


# Backwards-compatible alias for the original single-path API.
ingest = ingest_url
