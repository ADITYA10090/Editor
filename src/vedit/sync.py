"""Pull sources that CI already fetched into the HF cache into the local store."""

import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from . import hfcache
from .ingest import IngestError, ingest_file, lookup


@dataclass
class SyncResult:
    video_id: str
    hf_url: str
    local_path: Optional[str]
    skipped: bool
    error: Optional[str] = None


def sync_fetched(
    conn: sqlite3.Connection,
    root=None,
    on_event=None,
) -> List[SyncResult]:
    """Ingest every manifest entry not already in the local manifest table.

    Idempotent: a video already in the table is left alone, so this is safe to
    re-run after each CI fetch. One failure does not abandon the rest.
    """
    def emit(message: str) -> None:
        if on_event is not None:
            on_event(message)

    results: List[SyncResult] = []
    # None for a public dataset; a private one needs auth on every download.
    token = hfcache.hf_token(root)

    for entry in hfcache.read_manifests(root):
        video_id = entry["video_id"]
        hf_url = entry["hf_url"]

        existing = lookup(conn, video_id)
        if existing is not None:
            emit(f"{video_id}: already ingested")
            results.append(
                SyncResult(video_id, hf_url, existing["local_path"], skipped=True)
            )
            continue

        emit(f"{video_id}: downloading {hf_url}")
        with tempfile.TemporaryDirectory(prefix="vedit-sync-") as tmp:
            staged = Path(tmp) / video_id
            try:
                hfcache.download(hf_url, staged, token=token)
                result = ingest_file(conn, staged, video_id, source=hf_url)
            except (OSError, IngestError, ValueError) as exc:
                emit(f"{video_id}: FAILED — {exc}")
                results.append(
                    SyncResult(video_id, hf_url, None, skipped=False, error=str(exc))
                )
                continue

        emit(f"{video_id}: ingested -> {result.local_path} ({result.extension})")
        results.append(SyncResult(video_id, hf_url, result.local_path, skipped=False))

    return results
