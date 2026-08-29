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

Note on sandboxed sessions: outbound HTTPS goes through a policy-enforcing egress
proxy that may deny `www.youtube.com`, in which case `vedit ingest` fails at the
yt-dlp call with a `403 Forbidden` tunnel error. That is an environment policy,
not a pipeline bug — every other stage runs offline against `store/raw/`.

## Usage

```
vedit ingest <youtube_url>   # download + hash + probe, write a manifest row
vedit render <video_id>      # re-encode to store/render/<video_id>.mp4, write a job row
vedit status                 # every manifest entry and its job states
```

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
