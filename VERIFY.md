# VERIFY

Two halves, because the work splits cleanly along what the network allows.

**Part 1 runs here** — offline, synthetic, no YouTube and no HuggingFace.
**Part 2 runs on Kaggle** — the only place the real calls can happen.

Nothing in Part 1 proves the Kaggle calls work. That is the honest state: the
sandbox this was written in reaches neither YouTube nor `huggingface.co`, so
every network path below is written-and-unit-tested, not executed. Part 2 is
where it first meets reality.

---

## Part 1 — local, offline

Everything here should pass on any machine with Python and ffmpeg, with no
network and no `HF_TOKEN`.

### Install and test

```bash
apt-get install -y ffmpeg                       # supplies ffmpeg + ffprobe
pip install --break-system-packages -e '.[dev]'
pytest -q
```

Expect **110 passed**. The suite covers, entirely offline:

| Area | What is actually checked |
|---|---|
| `test_select.py` | duration bounds (inclusive at 360/1200), live exclusion, 3-year cutoff, view ranking, one dead channel not sinking the run, `videos.txt` round-tripping into the fetch parser |
| `test_events.py` | the candidate heuristic and its rejections, sub-half-second shots still getting sampled, transcript windowing, even sampling to the cap, HTML escaping of untrusted titles |
| `test_fetch.py` | manifest shape matching what `sync-fetched` reads, skip-when-cached, re-fetch when the manifest is missing, one failure not ending the batch |
| `test_ingest/render/media/sync/videos` | the pre-existing pipeline, unchanged |

### Heavy deps stay out of the offline path

The point of this check: `faster-whisper`, `mediapipe` and `scenedetect` are
Kaggle-only, and importing `vedit.events` must not need them.

```bash
python - <<'PY'
import vedit.events as ev, vedit.select, vedit.fetch, sys
heavy = [m for m in ("faster_whisper", "mediapipe", "scenedetect", "torch", "cv2")
         if m in sys.modules]
print("heavy modules imported:", heavy or "NONE")
print("heuristic still works:", [s.index for s in ev.find_candidates(
    [ev.Shot(0, 0, 5), ev.Shot(1, 5, 6), ev.Shot(2, 6, 12)], [True, False, True])])
try:
    ev.transcribe("x.mp4")
except ev.EventsError as exc:
    print("actionable error:", exc)
PY
```

Expect `NONE`, `[1]`, and an error naming `pip install 'vedit[events]'`.

### Clean install from git

```bash
python3 -m venv /tmp/v && /tmp/v/bin/pip install git+https://github.com/ADITYA10090/Editor
/tmp/v/bin/vedit --help
```

Expect the command list including `sync-fetched`. (Verified here against a
`git+file://` URL of this branch, which exercises the same build path.)

### The local pipeline, on a file you already have

```bash
vedit ingest --file <some.mp4> --video-id testvid0001
vedit render testvid0001
vedit status
```

`ingest` prints the container it detected **from the bytes**, not the filename.

### What Part 1 cannot tell you

`select`, `fetch` and `events` are exercised against stubs. Their real
counterparts — yt-dlp enumeration, HF upload, whisper, MediaPipe — have never
run. Part 1 passing means the logic and the wiring are right; it says nothing
about whether YouTube will serve Kaggle or whether the heuristic finds anything.

---

## Part 2 — Kaggle

Enable **Internet** in the notebook (Settings → Internet on), and a **GPU** if
you want whisper `large-v3` to finish this decade.

Add your token under **Add-ons → Secrets** as `HF_TOKEN`.

### Smoke run — 3 videos per channel

Run this first. It exercises every real call at a size where a mistake costs
minutes, not hours.

```python
# --- cell 1: install ---------------------------------------------------------
!pip install -q "vedit[events] @ git+https://github.com/ADITYA10090/Editor"
!apt-get -qq install -y ffmpeg

# --- cell 2: token from Kaggle Secrets --------------------------------------
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

# --- cell 3: select ----------------------------------------------------------
!curl -sO https://raw.githubusercontent.com/ADITYA10090/Editor/main/channels.txt
!python -m vedit.select --top 3

# --- cell 4: fetch -----------------------------------------------------------
!python -m vedit.fetch --urls-file videos.txt

# --- cell 5: the experiment --------------------------------------------------
!python -m vedit.events \
    --hf-repo aksklhere/vedit-raw-cache \
    --out-repo aksklhere/vedit-experiment \
    --limit-videos 3
```

**What each cell should print**

| Cell | Expected |
|---|---|
| 3 | a per-channel filter summary, then `selected N video(s) across 3 channel(s)` |
| 4 | `fetched N, skipped 0, failed 0` on a first run; `skipped N` on a re-run |
| 5 | shot and candidate counts per video, then a `contact_sheet.html` URL |

Open the contact sheet URL. **That page is the deliverable** — judge whether the
clips are actually meme cutaways.

### Real run — 15 per channel

Same block, two numbers changed:

```python
!python -m vedit.select --top 15
!python -m vedit.fetch --urls-file videos.txt
!python -m vedit.events \
    --hf-repo aksklhere/vedit-raw-cache \
    --out-repo aksklhere/vedit-experiment
```

Dropping `--limit-videos` analyses the whole cache; the 80-event cap still
applies, sampled evenly so no single video dominates. Budget hours, not minutes
— whisper on 45 videos of 6–20 minutes is the long pole. `fetch` is idempotent,
so if the notebook dies you can re-run the whole block and it resumes.

### Re-running `select` changes `videos.txt`

`select` overwrites `videos.txt` and `selection.json`. Going from `--top 3` to
`--top 15` re-selects from scratch, so the smoke run's 9 videos are a subset,
already cached, and `fetch` will skip them.

### If something fails

| Symptom | Cause |
|---|---|
| `Sign in to confirm you're not a bot` | YouTube is blocking the IP. Kaggle is usually fine; Actions never is. Retry later, or fall back to `vedit ingest --file`. |
| `HF_TOKEN is not set` | Cell 2 didn't run, or the secret is named differently. |
| `401` on upload | The token is read-only. It needs **write**. |
| `no candidate events found` | The heuristic found nothing. That is a **result**, not a crash — report it. |
| Whisper OOM | No GPU. Lower `--limit-videos`, or accept the wait. |

### Bring the results back

```bash
git pull                 # if manifests were committed from Kaggle
vedit sync-fetched       # HF cache -> local store/raw/
vedit render <video_id>
```

`sync-fetched` needs `HF_TOKEN` locally only if the dataset is private.
