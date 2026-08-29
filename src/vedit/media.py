"""Thin wrappers over ffprobe/ffmpeg and file hashing."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Optional


class MediaError(RuntimeError):
    """A shelled-out ffmpeg/ffprobe call failed."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file in chunks so large videos don't land in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_duration(path: Path) -> float:
    """Duration of a media file in seconds, via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise MediaError("ffprobe not found — install ffmpeg (see README)") from exc
    except subprocess.CalledProcessError as exc:
        raise MediaError(f"ffprobe failed for {path}: {exc.stderr.strip()}") from exc

    try:
        return float(json.loads(proc.stdout)["format"]["duration"])
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        raise MediaError(f"could not read duration from ffprobe output for {path}") from exc


# ffprobe reports a container as a comma-separated list of candidate names
# ("mov,mp4,m4a,3gp,3g2,mj2"), so pick by our own preference rather than by its
# ordering — otherwise every mp4 would come back as "mov".
_EXT_PREFERENCE = [
    ("mp4", "mp4"),
    ("webm", "webm"),
    ("matroska", "mkv"),
    ("mov", "mov"),
    ("avi", "avi"),
    ("flv", "flv"),
    ("mpegts", "ts"),
    ("mpeg", "mpg"),
    ("ogg", "ogv"),
    ("asf", "wmv"),
    ("3gp", "3gp"),
]

_EBML_MAGIC = b"\x1aE\xdf\xa3"


def probe_format(path: Path) -> str:
    """Container format name(s) reported by ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=format_name",
        "-of", "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise MediaError("ffprobe not found — install ffmpeg (see README)") from exc
    except subprocess.CalledProcessError as exc:
        raise MediaError(f"ffprobe failed for {path}: {exc.stderr.strip()}") from exc

    try:
        return json.loads(proc.stdout)["format"]["format_name"]
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        raise MediaError(f"could not read format from ffprobe output for {path}") from exc


def probe_video_codec(path: Path) -> Optional[str]:
    """Codec name of the first video stream (e.g. 'h264', 'av1'), or None."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name",
        "-of", "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise MediaError("ffprobe not found — install ffmpeg (see README)") from exc
    except subprocess.CalledProcessError as exc:
        raise MediaError(f"ffprobe failed for {path}: {exc.stderr.strip()}") from exc

    try:
        streams = json.loads(proc.stdout).get("streams") or []
    except json.JSONDecodeError:
        return None
    return streams[0].get("codec_name") if streams else None


def _ebml_doctype(path: Path) -> Optional[str]:
    """WebM and MKV share a container; only the EBML DocType tells them apart."""
    with open(path, "rb") as fh:
        head = fh.read(4096)
    if not head.startswith(_EBML_MAGIC):
        return None
    for doctype in (b"webm", b"matroska"):
        if doctype in head:
            return doctype.decode()
    return None


def detect_extension(path: Path) -> str:
    """Canonical file extension for a media file, read from its contents.

    Never inferred from the filename — a source may arrive misnamed, and the
    manifest is supposed to record what the bytes actually are.
    """
    doctype = _ebml_doctype(path)
    if doctype is not None:
        return "webm" if doctype == "webm" else "mkv"

    names = {n.strip() for n in probe_format(path).split(",")}
    for name, ext in _EXT_PREFERENCE:
        if name in names:
            return ext
    raise MediaError(f"unrecognised container for {path}: {sorted(names)}")


def transcode(src: Path, dest: Path, crf: int = 23) -> None:
    """Re-encode src to dest as H.264/AAC mp4."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(src),
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", "medium",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        str(dest),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise MediaError("ffmpeg not found — install ffmpeg (see README)") from exc
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise MediaError(f"ffmpeg failed encoding {src}:\n{tail}")
