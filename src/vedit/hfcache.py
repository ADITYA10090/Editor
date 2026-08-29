"""The HuggingFace raw cache: URL shape and the per-video manifest files.

YouTube is unreachable from most of where this project runs, so CI fetches
sources and mirrors them to a HF dataset. This module is the contract between
the workflow that writes manifests and `vedit sync-fetched`, which reads them —
they share it so the two cannot drift.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

DATASET = "aksklhere/vedit-raw-cache"
MANIFEST_DIR = "manifests"
REMOTE_EXT = "mp4"


def remote_name(video_id: str, ext: str = REMOTE_EXT) -> str:
    return f"{video_id}.{ext}"


def hf_resolve_url(video_id: str, dataset: str = DATASET, ext: str = REMOTE_EXT) -> str:
    return f"https://huggingface.co/datasets/{dataset}/resolve/main/{remote_name(video_id, ext)}"


def manifest_dir(root=None) -> Path:
    return Path(root or ".") / MANIFEST_DIR


def manifest_path(video_id: str, root=None) -> Path:
    return manifest_dir(root) / f"{video_id}.json"


def write_manifest(
    video_id: str,
    hf_url: str,
    fmt: str,
    duration: float,
    sha256: str,
    root=None,
) -> Path:
    """Write manifests/<video_id>.json.

    One file per video rather than a shared jsonl: parallel fetch jobs then
    never contend over the same file.
    """
    path = manifest_path(video_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "video_id": video_id,
        "hf_url": hf_url,
        "format": fmt,
        "duration": duration,
        "sha256": sha256,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


_REQUIRED = ("video_id", "hf_url")


def read_manifest(path) -> Dict:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in _REQUIRED if not data.get(k)]
    if missing:
        raise ValueError(f"{path}: manifest missing {', '.join(missing)}")
    return data


def read_manifests(root=None) -> List[Dict]:
    """Every manifest in manifests/, ordered by video_id."""
    directory = manifest_dir(root)
    if not directory.is_dir():
        return []
    return sorted(
        (read_manifest(p) for p in directory.glob("*.json")),
        key=lambda d: d["video_id"],
    )


def download(url: str, dest: Path, chunk_size: int = 1024 * 256) -> Path:
    """Stream a URL to disk. Kept dependency-free — urllib honours proxy env vars."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(partial, "wb") as fh:
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            fh.write(chunk)
    partial.replace(dest)
    return dest
