# vedit

Automated video-editing pipeline.

**Session 1 scope: plumbing only.** A video goes in, a file comes out. The render
stage's EDL is deliberately a no-op — it re-encodes the full source. No cutting,
no ML, no meme logic yet. What is real is the store layout, the manifest/jobs
schema, and the idempotency that lets every stage be re-run safely.

## Requirements

ffmpeg (supplies both `ffmpeg` and `ffprobe`) must be on PATH:

```
apt-get install ffmpeg
```

In this environment pip needs `--break-system-packages` (the interpreter is an
externally-managed system Python):

```
pip install --break-system-packages -e .
pip install --break-system-packages pytest
```

## Where downloads run

`vedit ingest` is the only stage that touches the network, and it is meant to run
**outside** any sandboxed/agent environment — locally, or on Kaggle. YouTube
serves media from `googlevideo.com` CDN hosts that rotate per request, so an
egress allowlist is not a workable approach; don't try to open one.

In an agent session the egress proxy denies `www.youtube.com` and ingest fails at
the yt-dlp call with `Tunnel connection failed: 403 Forbidden`. That is the
environment's policy, not a pipeline bug, and it is *not* fixed by dropping the
local sandbox — the proxy sits below that layer. When ingest is needed from such
a session, hand the command to a human to run.

Every other stage (`render`, `status`, the tests) is fully offline: it reads what
is already in `store/raw/` and needs nothing but ffmpeg. So the normal split is
to ingest outside the sandbox, then do all remaining work inside it.

Watch for a stale short-circuit when testing: because ingest keys on `video_id`,
a manifest row that was seeded by hand will make a later *real* ingest print
`already ingested` and skip the download. Clear the row (or `store/`) before
treating an ingest run as genuine.

## Usage

```
vedit ingest <youtube_url>                        # download via yt-dlp
vedit ingest --file <path> --video-id <id>        # adopt a file already on disk
vedit render <video_id>                           # re-encode to store/render/<video_id>.mp4
vedit status                                      # manifest entries and job states
```

`--file` exists because ingest often cannot run where the rest of the pipeline
runs (see below). Download the source however you like, then hand vedit the
file; everything downstream is identical to the yt-dlp path.

### Containers

The source container is sniffed from the file's own bytes — never from its
filename, which may lie — and stored in the manifest's `format` column as a
plain extension (`webm`, `mp4`, `mkv`, …). The raw file lands at
`store/raw/<video_id>.<detected_ext>`. Nothing on the ingest side assumes mp4.

WebM and MKV share one container, so ffprobe reports both as `matroska,webm`;
they are told apart by the EBML DocType in the file header.

Render output *is* always `.mp4` — that is the encode target (libx264/aac), not
an assumption about the input.

Both commands are idempotent. A second `ingest` of the same video prints
`already ingested` and does not re-download; a second `render` prints
`already rendered` and does not re-encode.

## Layout

```
store/
  vedit.db              SQLite: manifest + jobs
  raw/{video_id}.mp4    downloaded source
  render/{video_id}.mp4 render output
```

`store/` is gitignored in full — no video or database ever gets committed. The
store root can be relocated with the `VEDIT_STORE` env var, which is how the
tests keep off the real one.

## Schema

`manifest` — one row per source video, keyed by `video_id`:
`url`, `format`, `duration_seconds`, `sha256`, `downloaded_at`, `local_path`.

`jobs` — one row per unit of work:
`video_id`, `stage`, `code_version`, `config_hash`, `state`
(`pending|running|done|failed`), `attempts`, `artifact_path`, timestamps.

The idempotency key is the `UNIQUE (video_id, stage, code_version, config_hash)`
constraint. Bumping `code_version` or changing the config (and so `config_hash`)
makes a re-run a *new* job rather than a duplicate, so output can be
regenerated when the code changes without ever double-encoding for the same
inputs. Render currently pins `code_version="v0"` and `config_hash="noop"`.

A `failed` job re-runs on the next invocation and increments `attempts` on the
same row; only a `done` job short-circuits.

## Tests

```
pytest
```

Network and ffmpeg are stubbed — the tests cover the idempotency logic and the
jobs uniqueness constraint, and never download or encode anything.
