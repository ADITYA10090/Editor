#!/usr/bin/env python3
"""Fetch one video from YouTube and mirror it into the HF raw cache.

Idempotent by design — the workflow is re-run every time a URL is added to
videos.txt, so the common case is "already cached, do nothing":

  cached + manifest present -> nothing to do
  cached, manifest missing  -> rebuild the manifest from the cached copy
  not cached                -> download from YouTube, upload, write manifest

The token comes from the HF_TOKEN environment variable only; it is never
passed on the command line, where it would show up in process listings and logs.
"""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from vedit.hfcache import DATASET, hf_resolve_url, manifest_path, remote_name, write_manifest
from vedit.media import detect_extension, probe_duration, sha256_file

FORMAT_SELECTOR = (
    "bestvideo[height>=480][height<=720][ext=mp4]+bestaudio[ext=m4a]/"
    "best[height>=480][ext=mp4]"
)


def download_from_youtube(url: str, video_id: str, workdir: Path) -> Path:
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
        raise SystemExit(f"yt-dlp wrote nothing for {video_id}")
    return candidates[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--workdir", default="_fetch")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set", file=sys.stderr)
        return 1

    video_id = args.video_id
    workdir = Path(args.workdir)
    api = HfApi(token=token)
    api.create_repo(args.dataset, repo_type="dataset", exist_ok=True)

    path_in_repo = remote_name(video_id)
    cached = api.file_exists(args.dataset, path_in_repo, repo_type="dataset")
    manifest = manifest_path(video_id)

    if cached and manifest.exists():
        print(f"{video_id}: already cached and manifested — skipping")
        return 0

    if cached:
        print(f"{video_id}: already cached; rebuilding manifest from the cached copy")
        local = Path(
            hf_hub_download(
                args.dataset,
                path_in_repo,
                repo_type="dataset",
                token=token,
                local_dir=str(workdir),
            )
        )
    else:
        print(f"{video_id}: downloading from YouTube")
        local = download_from_youtube(args.url, video_id, workdir)
        print(f"{video_id}: uploading to {args.dataset}/{path_in_repo}")
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=path_in_repo,
            repo_id=args.dataset,
            repo_type="dataset",
            commit_message=f"cache {video_id}",
        )

    written = write_manifest(
        video_id=video_id,
        hf_url=hf_resolve_url(video_id, args.dataset),
        fmt=detect_extension(local),
        duration=probe_duration(local),
        sha256=sha256_file(local),
        root=".",
    )
    print(f"{video_id}: wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
