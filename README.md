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

### Acquisition, on Kaggle

Acquisition runs on Kaggle (or any machine with a residential IP), in three
steps. Only the producer moved — `manifests/` and `sync-fetched` are unchanged.

```
channels.txt ──> [python -m vedit.select --top N] ──> videos.txt + selection.json
                                                            │
                 [python -m vedit.fetch] ──> HF aksklhere/vedit-raw-cache
                            │
                            └──> manifests/<video_id>.json
                                            │
                              vedit sync-fetched ──> store/raw/
```

```
python -m vedit.select --top 40           # enumerate + filter + rank (no download)
python -m vedit.fetch --urls-file videos.txt   # download + upload to the HF cache
vedit sync-fetched                        # HF cache -> local store (runs anywhere)
```

`select` works in two stages, because the cheap data and the trustworthy data
are not the same data:

1. **Flat enumeration** (nothing downloaded) keeps videos of 6–20 minutes that
   aren't livestreams, then ranks by view count.
2. **A real per-video date lookup** walks down that ranking until N videos pass
   the three-year cutoff, stepping over older ones so you still get N.

The age check has to happen at stage 2: flat enumeration does not return
`upload_date`, so filtering on it earlier silently does nothing — which it did,
while reporting hundreds of videos as "kept with unknown date" and implying a
cutoff had been applied. The cost is bounded by N rather than channel size.
`--skip-date-check` skips stage 2, and then says so in both the summary and
`selection.json` (`age_filter_applied: false`) so an unfiltered selection cannot
be mistaken for a filtered one.

A channel that fails to enumerate is logged and skipped rather than sinking the
run; a video whose date lookup fails is kept and counted, since a rate-limit
shouldn't quietly shrink the selection.

`fetch` is idempotent: a video already in the cache *with a manifest* is
skipped, so re-running after adding URLs is cheap. A video cached without a
manifest is re-fetched, since `sync-fetched` cannot see it otherwise.
`--force-refetch` overrides all of that and re-downloads every listed video,
overwriting the cached copy and its manifest — for repairing a cache full of
files fetched in a codec that can't be analysed.

#### Why not GitHub Actions

The first version of this ran as a `workflow_dispatch` Actions workflow. It is
deleted. YouTube blocks Actions' datacenter IP ranges outright:

```
ERROR: [youtube] <id>: Sign in to confirm you're not a bot.
```

That is not a configuration problem — Actions is the environment YouTube refuses
hardest, so the whole approach was a dead end. Everything else about the run
worked (HF auth, `create_repo`, the existence check), which is why only the
*producer* changed. Cookie-passing or a self-hosted runner could revive it;
neither is worth the maintenance next to just running acquisition where the
network already works.

### The signal-check experiment

```
python -m vedit.events --hf-repo aksklhere/vedit-raw-cache \
                       --out-repo aksklhere/vedit-experiment --limit-videos 3
```

Tests one hypothesis: **a meme insert is a short shot with no face, between two
shots that have one** — the creator cuts away from themselves to a reaction
image, then back. For each candidate it cuts a 3s clip and keeps the 10s of
speech leading in, caps the set at 80 events sampled evenly across videos, and
publishes a `contact_sheet.html` so a human can judge whether the heuristic
caught anything real.

This decides no edits. It is evidence about whether the signal exists at all,
and it is expected that some candidates are false positives — that is the
finding, not a bug.

**Codecs matter here.** An mp4 can contain AV1, which OpenCV (and so
PySceneDetect and the face pass) cannot decode — it silently yields zero frames
and therefore zero shots. `fetch` pins `vcodec^=avc1` (H.264) ahead of any
fallback, and `events` verifies a file actually decodes before analysing it,
transcoding to H.264 when it doesn't. A video that returns zero shots despite
having a real duration raises rather than returning an empty list: a run that
never executed the heuristic must never be reported as "the heuristic found
nothing". Needs the extra: `pip install 'vedit[events]'`
(faster-whisper, PySceneDetect, MediaPipe). Those imports are lazy, so the base
install and the offline test suite never touch them.

### Credentials

The token lives in two different places, and they are not interchangeable:

| Where | Mechanism | Why |
|---|---|---|
| Kaggle | `HF_TOKEN` from Kaggle Secrets → env var | Needed to **upload**, always. |
| Local / Codespace | `HF_TOKEN` env var, or a gitignored `.env` | Only needed to **download** a **private** dataset. |

A public dataset downloads anonymously and needs no local credential at all.
Copy `.env.example` to `.env` if you want one; `.env` is gitignored, and the
environment variable takes precedence so CI never picks up a stray local file.
In a Codespace, a Codespaces secret is better than a file — it is injected as an
env var and never touches the disk.

Your HF **username is not a secret** — it is part of the dataset id in
`hfcache.py` and appears in every download URL. Only the token needs protecting.

`vedit sync-fetched` ingests anything in `manifests/` that the local manifest
table lacks. It re-sniffs each file's container locally rather than trusting the
json, and one failed download does not abandon the others.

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
