# Architecture

## Topology

```
 Browser (any device)
    │  HTML/CSS/JS + fetch()
    ▼
 Control site  ── app.py (serve mode): Flask, SQLite, file storage
    ▲   │       (PythonAnywhere, CPU)
    │   │  HTTPS, X-Worker-Key
    │   ▼
    │  pull: POST /api/internal/jobs/claim
 GPU worker ─── app.py (worker mode), anywhere with a GPU
    │
    ▼
 RVC WebUI clone ── the actual model code (MIT), driven by subprocess
```

The worker initiates every connection. Nothing on the GPU machine needs to
be reachable from the internet, which keeps the deployment story simple and
safe: the only public surface is the control site.

## Components

The whole backend is a **single file, `app.py`** (two roles: `python app.py`
serves the control site, `python app.py worker` runs the GPU daemon). Its
sections, in file order:

### Control site (Flask, serve mode)

| Section | Responsibility |
| --- | --- |
| Configuration | JSON config with env overrides, first-run bootstrap (`python app.py setup`) |
| Database | SQLite (WAL), per-request connections, serialized writes, `BEGIN IMMEDIATE` transactions that stay safe across PythonAnywhere's WSGI processes |
| Input validation | magic-byte sniffing for WAV/MP3/FLAC and torch `.pth` |
| File storage | on-disk layout, unguessable stored names, quota accounting |
| Security | `X-Worker-Key` for internal endpoints, optional `site_access_key` for the UI |
| Job engine | queue: atomic claim, progress, artifact intake, cancel, stale-job reaper |
| REST APIs | pages, auth, dashboard, models, uploads, convert, jobs, internal (below) |
| CLI | `serve` / `setup` / `selftest` / `check` / `worker` subcommands |

No background threads anywhere: the reaper and worker-online checks are
evaluated lazily inside read endpoints, which suits PythonAnywhere's
request-scoped web workers.

### Frontend (`frontend/index.html`, one file, vanilla JS)

The whole UI is a single self-contained HTML file (no framework, no build
step): an inline `<style>` with the design system and inline `<script>`
blocks that used to be separate files. A tiny client-side router switches
views — the backend serves this one file for `/`, `/models`, `/studio`,
`/uploads`, `/history` and `/login`, and the router picks the initial view
from the path, then navigates by hash (`#/models`, `#/studio?model=12`).
Script blocks, in load order:

- `api` — fetch wrapper with the site key and XHR upload progress
- `app` — shared shell (sidebar, topbar, toasts, worker pill, formatters,
  nav counters); boots only when the shell renders, so the login view
  never polls and cannot trigger 401 redirect loops
- SPA core — page registry, `maybe(id, fn)` guards that stop inactive
  pages' timers and refreshes from touching the DOM, `onLeave` cleanup
  hooks (audio players are destroyed when you navigate away), and a
  serialised navigation queue so a slow page render can never overwrite a
  newer view
- `waveform` / `player` — waveform component decodes audio in the browser
  and renders real min/max peaks to canvas; the player is a full audio
  player (play/pause, seek by clicking the waveform, volume)
- one controller per view (dashboard, models, studio, uploads, history) —
  each still an isolated IIFE that registers its entry function
- router + login gate — initial route from path or hash; `/login` swaps
  in the passcode view (the shell is removed and rebuilt after unlock)

### AI worker (worker mode, same file)

The daemon loop: heartbeat → claim → execute → report → cleanup. The RVC
integration sections:

- environment — validates the RVC clone + assets, probes torch/CUDA
  (`python app.py check`)
- stage runner — subprocess supervision with log-tail progress parsing
  (`进度：x/y` batch counters, `轮次：N` epoch lines), process-tree kill on
  cancel, `RVC_CUDA_GRAPH=0` for training (as the WebUI does)
- training pipeline — the exact 5-stage pipeline `webui.py` runs, including
  filelist generation (with mute samples) and the v2 config copy
- inference + separation — `infer/cli.py` wrapper; music mode = PyMSS
  separation → vocal conversion → numpy remix with the untouched
  instrumental
- artifacts: `assets/weights/<exp>.pth` + `assets/indices/<exp>_added_*.index`

## REST API (browser)

| Method & path | Purpose |
| --- | --- |
| `GET /api/health`, `GET /api/stats` | health; dashboard aggregate |
| `GET /api/worker-status` | worker online/offline + capabilities |
| `GET/POST /api/models`, `PATCH/DELETE /api/models/<id>` | model CRUD |
| `GET/POST /api/models/<id>/recordings`, `DELETE …/recordings/<uid>` | dataset management |
| `POST /api/models/<id>/train`, `GET /api/models/<id>/jobs` | queue training, per-model jobs |
| `GET /api/models/<id>/weights`, `…/index` | download trained artifacts |
| `POST /api/uploads`, `GET /api/uploads`, `DELETE /api/uploads/<id>` | audio library (WAV/MP3/FLAC, sniffed) |
| `GET /api/uploads/<id>/file` | Range-served audio for playback |
| `POST /api/convert` | queue conversion (pitch, f0 method, index rate, protect, music mode, output format) |
| `GET /api/jobs`, `GET /api/jobs/<id>`, `POST /api/jobs/<id>/cancel` | history, progress, cancel |
| `GET /api/jobs/<id>/output` | stream converted audio |

## Worker protocol (`/api/internal/*`, `X-Worker-Key`)

1. `POST /heartbeat {worker_id, capabilities, current_job_id}` — every ~20 s
2. `POST /jobs/claim {worker_id}` → **204** (queue empty) or a job spec:
   `train` jobs carry dataset download tokens; `convert` jobs carry
   weights/index/input tokens. Claims are atomic (`BEGIN IMMEDIATE`) so
   concurrent workers never collide.
3. `GET /files/<token>` — stream job inputs (tokens are single-job, ~2 h TTL)
4. `POST /jobs/<id>/progress {progress, stage, detail}` — response includes
   `cancel_requested`; a 409 means the job was closed server-side
5. `POST /jobs/<id>/result` (multipart `weights`/`index`/`output` + `meta`
   JSON) — artifacts validated (zip magic for `.pth`, audio sniffing) and
   attached; `POST /jobs/<id>/fail {error}` for failures

Job lifecycle: `queued → running → succeeded | failed | canceled`, with
`heartbeat_at` refreshed by every progress post. A running job silent for
`job_stale_after_sec` (default 900 s) is failed by the reaper — that is how
a crashed GPU machine surfaces as *failed* rather than hanging forever.

## Data model (SQLite)

- `models` — name, description, sample_rate (40k/48k), version (v2),
  epochs/batch/f0-method/save-every, status (`draft|queued|training|ready|failed`),
  consent attestation, dataset minutes
- `uploads` — kind (`dataset|convert_input|model_weights|model_index|output`),
  original + stored names, size, duration, links to model/job
- `jobs` — type (`train|convert`), status, progress, stage, detail, params
  JSON, error, worker, output link, cancel flag, timestamps
- `workers` — heartbeat, capabilities JSON, current job
- `file_tokens` — job-scoped download tokens

Storage accounting (quota, dashboard breakdown) reads the `uploads` table —
cheap and exact.

## Security

- **Worker key**: shared secret on internal endpoints; grants upload of
  artifacts only.
- **Site passcode** (optional): when `site_access_key` is set, all pages and
  `/api/*` (except auth) require it via cookie/`X-Site-Key`.
- **Upload validation**: extension + magic bytes; per-file and quota limits
  enforced before bytes land.
- **Path safety**: files are stored under server-generated names; serving
  uses `send_from_directory`/`stored_path` with traversal rejection.
- **Consent gating**: the backend refuses model creation and conversion
  jobs without an explicit ownership/permission attestation.
- Everything user-visible travels over HTTPS to the control site; worker
  keys never appear in URLs.

## Failure modes

| Event | Behaviour |
| --- | --- |
| GPU machine dies mid-job | heartbeat stops → reaper marks job failed after 15 min; model returns to a truthful state |
| Worker offline while jobs queued | jobs stay queued; UI shows the offline banner |
| Bad artifact upload | result endpoint rejects, job failed with the reason |
| User cancels | queued jobs die instantly; running jobs are killed at the next progress check (~2 s) |
| Storage full | uploads rejected with 507 and quota detail |
