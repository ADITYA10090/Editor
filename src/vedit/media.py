"""Thin wrappers over ffprobe/ffmpeg and file hashing."""

import hashlib
import json
import subprocess
from pathlib import Path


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
