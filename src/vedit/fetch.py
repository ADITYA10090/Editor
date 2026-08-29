"""Download selected videos and mirror them to the HF cache.

    python -m vedit.fetch --urls-file videos.txt

Runs where YouTube is reachable — Kaggle or a laptop, never a sandboxed agent
session and never GitHub Actions (YouTube blocks Actions runner IPs with
"Sign in to confirm you're not a bot").

Idempotent: a video already in the cache with a manifest is skipped, so this is
safe to re-run after adding URLs. Manifests are written in exactly the shape
`vedit sync-fetched` reads.
"""

import argparse
import logging
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import hfcache
from .media import detect_extension, probe_duration, sha256_file
from .videos import VideoListError, parse_videos_file

log = logging.getLogger("vedit.fetch")

# Pin the CODEC, not just the container. An mp4 can hold AV1, and OpenCV (so
# PySceneDetect and the face pass) cannot decode AV1 on Kaggle — it reports zero
# frames. avc1 is H.264. The unconstrained branch is last so a video with no
# H.264 rendition still fetches; vedit.events transcodes those before analysis.
FORMAT_SELECTOR = (
    "bestvideo[height>=480][height<=720][vcodec^=avc1]+bestaudio[ext=m4a]/"
    "best[height>=480][vcodec^=avc1]/"
    "bestvideo[height>=480][height<=720]+bestaudio"
)


class FetchError(RuntimeError):
    pass


@dataclass
class FetchResult:
    video_id: str
    status: str            # "fetched" | "skipped" | "failed"
    hf_url: Optional[str] = None
    error: Optional[str] = None


def download(url: str, video_id: str, workdir: Path) -> Path:
    """yt-dlp one video into workdir. Returns the file actually written."""
    import yt_dlp

    workdir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": FORMAT_SELECTOR,
        "outtmpl": str(workdir / f"{video_id}.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        produced = Path(ydl.prepare_filename(info))

    if produced.exists():
        return produced
    candidates = sorted(workdir.glob(f"{video_id}.*"))
    if not candidates:
        raise FetchError(f"yt-dlp wrote nothing for {video_id}")
    return candidates[0]


def _api(dataset: str, token: str):
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(dataset, repo_type="dataset", exist_ok=True)
    return api


def fetch_one(
    api,
    entry: Dict[str, str],
    dataset: str,
    root: Path,
    workdir: Path,
    force: bool = False,
) -> FetchResult:
    video_id = entry["video_id"]
    path_in_repo = hfcache.remote_name(video_id)
    manifest = hfcache.manifest_path(video_id, root)

    if not force and manifest.exists() and api.file_exists(
        dataset, path_in_repo, repo_type="dataset"
    ):
        log.info("%s: already cached", video_id)
        return FetchResult(video_id, "skipped", hfcache.hf_resolve_url(video_id, dataset))

    try:
        log.info("%s: downloading", video_id)
        local = download(entry["url"], video_id, workdir)

        log.info("%s: uploading to %s", video_id, dataset)
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=path_in_repo,
            repo_id=dataset,
            repo_type="dataset",
            commit_message=f"cache {video_id}",
        )

        hf_url = hfcache.hf_resolve_url(video_id, dataset)
        hfcache.write_manifest(
            video_id=video_id,
            hf_url=hf_url,
            fmt=detect_extension(local),
            duration=probe_duration(local),
            sha256=sha256_file(local),
            root=root,
        )
        local.unlink(missing_ok=True)
        return FetchResult(video_id, "fetched", hf_url)
    except Exception as exc:  # one bad video must not end the batch
        log.warning("%s: FAILED — %s", video_id, exc)
        return FetchResult(video_id, "failed", error=str(exc))


def fetch_all(
    entries: Sequence[Dict[str, str]],
    dataset: str = hfcache.DATASET,
    root=None,
    token: Optional[str] = None,
    force: bool = False,
) -> List[FetchResult]:
    root = Path(root or ".")
    token = token or hfcache.hf_token(root)
    if not token:
        raise FetchError(
            "HF_TOKEN is not set — export it or put it in .env (see .env.example)"
        )

    if force:
        log.warning("--force-refetch: re-downloading and OVERWRITING every cached file")

    api = _api(dataset, token)
    results: List[FetchResult] = []
    with tempfile.TemporaryDirectory(prefix="vedit-fetch-") as tmp:
        workdir = Path(tmp)
        for entry in entries:
            results.append(fetch_one(api, entry, dataset, root, workdir, force=force))
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urls-file", default="videos.txt")
    parser.add_argument("--hf-repo", default=hfcache.DATASET)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--force-refetch",
        action="store_true",
        help="re-download and overwrite even when the file is already in the cache "
             "(use after a bad fetch, e.g. videos cached in an undecodable codec)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        entries = parse_videos_file(args.urls_file)
    except VideoListError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not entries:
        print(f"{args.urls_file} lists no videos — run `python -m vedit.select` first")
        return 1

    try:
        results = fetch_all(
            entries, dataset=args.hf_repo, root=args.root, force=args.force_refetch
        )
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    fetched = sum(r.status == "fetched" for r in results)
    skipped = sum(r.status == "skipped" for r in results)
    failed = [r for r in results if r.status == "failed"]

    print(f"\nfetched {fetched}, skipped {skipped}, failed {len(failed)}")
    for result in failed:
        print(f"  {result.video_id}: {result.error}")
    return 1 if failed and not (fetched or skipped) else 0


if __name__ == "__main__":
    raise SystemExit(main())
