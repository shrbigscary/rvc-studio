# RVC Voice Conversion Studio

A complete, production-shaped voice-conversion workstation: train an AI model
on your own voice recordings with the open-source
[Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
(RVC) stack, then convert any recording into that voice — with real training
progress, real processing, and real artifacts. No fake progress bars, no
placeholder buttons.

```
┌────────────────────────────────┐              ┌────────────────────────────────┐
│  Control site (PythonAnywhere) │   HTTPS      │  AI worker (any GPU machine)   │
│  app.py (serve mode)           │◀─────────────│  app.py (worker mode)          │
│  Flask + SQLite + file storage │─────────────▶│  runs the actual RVC codebase  │
│  serves the web UI + REST API  │  progress +  │  train · convert · separate    │
│  queues jobs, tracks progress  │  artifacts   │  (no inbound ports needed)     │
└────────────────────────────────┘              └────────────────────────────────┘
```

**One Python file, one HTML file.** `app.py` contains the entire backend:
run it as `python app.py` for the control site (PythonAnywhere), or as
`python app.py worker` on a GPU machine. The whole web UI — every page,
style and script — is a single self-contained `frontend/index.html`
(plain HTML/CSS/JS, no build step, no framework; a small client-side
router switches views, so `/models`, `/studio`, `/uploads`, `/history`
and `/login` are all views of that one file).

## Features

- **Voice model creation** — upload multiple WAV/MP3/FLAC recordings of a
  voice you own, name the model, configure epochs/batch/sample-rate/F0
  method, and queue real RVC v2 training with live stage-by-stage progress
  (slicing → F0 → HuBERT features → epochs → index). Trained `.pth` weights
  and the retrieval `.index` are stored back on the control site and can be
  downloaded, renamed, retrained or deleted at any time.
- **Conversion studio** — drop any audio file, pick a trained model, tune
  pitch/transpose, F0 method, feature-match rate, voiceless protection and
  output format; watch real progress while the GPU worker processes it, then
  preview both waveforms side-by-side and download the result.
- **Music mode** — songs are handled through a properly licensed separation
  workflow (RVC 2.3's PyMSS/MSST backend): vocals are isolated, only the
  vocal stem is converted, and the original instrumental is remixed back
  untouched.
- **Dashboard** — my voice models, recent projects, audio uploads, processing
  history, storage usage with per-type breakdown, live model-training
  status, and GPU worker health, plus a 14-day activity chart.
- **Design** — dark, FL-Studio-inspired interface with purple/blue accents,
  rounded panels, smooth animations, canvas waveform visualisations,
  drag-and-drop upload zones and responsive layouts.
- **Real distributed architecture** — the website backend is lightweight and
  CPU-only (made for PythonAnywhere); all AI work runs in the separate
  `worker` mode of the same file on a GPU machine that *pulls* jobs over
  HTTPS.

## Repository layout

```
rvc-studio/
├── app.py                     # THE backend: control server + GPU worker
│                              #   (config, SQLite, storage, job engine, all
│                              #    REST APIs, worker daemon, RVC runner, CLI)
├── frontend/
│   └── index.html             # THE web UI: one self-contained file — all
│                              #   pages, styles, components, controllers
│                              #   (SPA with hash routing + login view)
├── docs/
│   ├── DEPLOYMENT_PYTHONANYWHERE.md   # hosting the control site
│   ├── DEPLOYMENT_AI_SERVICE.md       # GPU machine setup, deep guide
│   └── ARCHITECTURE.md                # protocol, data model, security notes
├── scripts/smoke_test_control.py      # full backend test (35 checks)
├── setup_pythonanywhere.sh            # one-shot setup helper
├── config.example.json
├── requirements.txt                   # Flask + requests
└── wsgi.py                            # PythonAnywhere WSGI entry point
```

## Quick start (local, single machine)

Works fully on one machine if it has a GPU; without a GPU you can still use
the whole UI — jobs simply stay **queued** until a worker connects.

```bash
# 1. control backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py setup          # creates instance/config.json + self-test
python app.py                # → http://127.0.0.1:5000

# 2. GPU worker (needs the RVC clone — see docs/DEPLOYMENT_AI_SERVICE.md)
python app.py check --rvc-root /path/to/RVC-WebUI     # verify environment
python app.py worker \
    --control http://127.0.0.1:5000 \
    --worker-key <from instance/config.json> \
    --rvc-root /path/to/RVC-WebUI
```

## app.py commands

| Command | What it does |
| --- | --- |
| `python app.py` | run the control server locally (dev) |
| `python app.py setup [--site-key K] [--worker-key K] [--quota-mb N]` | create config, self-test, print the exact PythonAnywhere WSGI snippet |
| `python app.py selftest [--url https://… --key K]` | verify an installation (in-process or against a live site) |
| `python app.py check [--rvc-root PATH]` | validate a GPU worker machine (RVC assets, torch/CUDA) |
| `python app.py worker --control URL --worker-key KEY --rvc-root PATH` | start the GPU worker daemon |

## Deploying for real

| Guide | Where |
| --- | --- |
| Control site on **PythonAnywhere** (CPU, free tier works) | [docs/DEPLOYMENT_PYTHONANYWHERE.md](docs/DEPLOYMENT_PYTHONANYWHERE.md) |
| **AI processing service** on a GPU machine (cloud or home) | [docs/DEPLOYMENT_AI_SERVICE.md](docs/DEPLOYMENT_AI_SERVICE.md) |
| Architecture, job protocol, data model, security | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |

## Ethics, consent & licensing

- The UI **requires** an explicit ownership/permission attestation before a
  model can be created and before any conversion job runs. Only use voices
  you own or have written permission to use.
- RVC is **MIT-licensed**; its pretrained base models were trained on the
  open VCTK corpus (see the RVC README). This project adds no model code of
  its own — it orchestrates RVC's own scripts.
- PyMSS separation models carry individual licenses (several are
  non-commercial). Review the model license before commercial use.
- See [LICENSE-NOTICES.md](LICENSE-NOTICES.md) for details.

## Verification

```bash
python scripts/smoke_test_control.py     # 35-check backend + worker-protocol test
python app.py selftest                   # in-process self-test
python app.py check                      # GPU environment validation
```

The smoke test runs the app in-process on a throwaway data directory and
exercises model CRUD, upload validation, training submission, the worker
protocol (heartbeat → claim → progress → result), cancellation and cascade
deletion.
