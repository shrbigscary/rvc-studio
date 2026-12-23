# Deploying the AI-processing service (GPU worker)

This is the complete guide for the machine that runs the actual RVC
workloads. The worker is `worker` mode of the same single `app.py` file that
runs the control site — on the GPU machine you only need `app.py` plus the
RVC codebase and its Python environment.

## Why a separate service

PythonAnywhere (and most shared hosts) cannot run GPU workloads. RVC
training needs an NVIDIA GPU with several GB of VRAM; inference is fast on
GPU and impractically slow on CPU. RVC Studio therefore splits cleanly:

- **control site** — `python app.py` (serve mode): queues jobs, stores
  files, tracks progress (CPU, cheap hosting)
- **AI worker** — `python app.py worker`: pulls jobs, runs RVC, uploads
  artifacts (GPU, anywhere)

The worker initiates **all** connections outbound, so the GPU machine can
sit behind NAT/firewalls — a home desktop, a rented box, or a cloud GPU
instance all work without inbound ports or port forwarding.

## Hardware guidance

| Workload | Minimum | Comfortable |
| --- | --- | --- |
| Training (10–60 min datasets, 200 epochs) | 6 GB VRAM GTX 1660 | 12 GB+ RTX 3060/4060+ |
| Conversion | any CUDA GPU | 6 GB+ |
| Separation (music mode, BS-Roformer) | 6 GB VRAM | 8 GB+ |

Disk: ~20 GB (PyTorch + RVC + assets + job scratch). RAM: 16 GB recommended.

## 1. Install the RVC codebase and its environment

> The worker never reimplements RVC — it runs the project's own scripts.
> Pin the repo version for reproducibility.

```bash
sudo apt update && sudo apt install -y python3.12 python3.12-venv \
    ffmpeg unzip libsndfile1   # Ubuntu 24.04; adapt for your distro

git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI ~/RVC
cd ~/RVC
git log -1 --format="%H %cd"

python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Torch (pick one):

```bash
# NVIDIA RTX 50-series:
python -m pip install torch==2.7.1+cu128 torchaudio==2.7.1+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
# Earlier NVIDIA GPUs:
python -m pip install torch==2.7.1+cu118 torchaudio==2.7.1+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
```

RVC's pinned dependencies (note the repo's filename spelling
`requirments_*`):

```bash
python -m pip install -r requirments_cu118_py312.txt   # or cu128 / cpu
python -m pip install requests                         # the worker's own dep
```

Sanity check:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 2. Download RVC model assets

```bash
python -m pip install --upgrade huggingface_hub

# Required for inference + feature extraction
hf download lj1995/VoiceConversionWebUI --revision main \
  --include "hubert_base/*" --local-dir assets
hf download lj1995/VoiceConversionWebUI rmvpe.pt --revision main \
  --local-dir assets/rmvpe

# Required for training (v2 base models + silence data)
hf download lj1995/VoiceConversionWebUI --revision main \
  --include "pretrained/*" "pretrained_v2/*" --local-dir assets
hf download lj1995/VoiceConversionWebUI mute.zip --revision main \
  --local-dir .model-downloads
python -m zipfile -e .model-downloads/mute.zip logs

# Required only for music mode (vocal/instrumental separation)
hf download lj1995/VoiceConversionWebUI --revision main \
  --include "pymss_weights/*" --local-dir assets
```

## 3. Install the worker

Copy `app.py` (the single file) onto the GPU machine — e.g.:

```bash
mkdir -p ~/rvc-studio
scp control-machine:rvc-studio/app.py ~/rvc-studio/   # or git clone / download
```

The worker deliberately runs with the **same interpreter as RVC** (inside
`~/RVC/.venv`): its subprocesses call that interpreter so every stage
resolves RVC's dependencies automatically.

## 4. Configure and verify

```bash
source ~/RVC/.venv/bin/activate
export RVS_CONTROL_URL=https://USERNAME.pythonanywhere.com
export RVS_WORKER_KEY=<worker key printed by `python app.py setup` on the control site>
export RVS_RVC_ROOT=$HOME/RVC

python ~/rvc-studio/app.py check
```

Expected output on a healthy GPU box:

```
RVC root:      /home/you/RVC
python:        3.12.x
torch:         2.7.1+cu118
compute:       GPU (NVIDIA GeForce RTX 4070)
rvc ready:     True
pretrained:    {'40k': True, '48k': True}
mute data:     True
separation:    True
```

Any `False` maps to a missing piece from step 2 — the check output tells
you which.

## 5. Run

```bash
python ~/rvc-studio/app.py worker            # foreground
python ~/rvc-studio/app.py worker --gpu 1    # pick a GPU
```

Useful flags: `--worker-id` (name shown on the dashboard), `--device cpu`
(for testing without GPU), `--poll-interval`, `--timeout`, `--workdir`.
Full list: `python app.py worker --help`.

For production use systemd so the worker survives reboots and crashes:

```ini
# /etc/systemd/system/rvc-worker.service
[Unit]
Description=RVC Studio GPU worker
After=network-online.target

[Service]
User=youruser
WorkingDirectory=/home/youruser
Environment=RVS_CONTROL_URL=https://USERNAME.pythonanywhere.com
Environment=RVS_WORKER_KEY=SECRET
Environment=RVS_RVC_ROOT=/home/youruser/RVC
ExecStart=/home/youruser/RVC/.venv/bin/python /home/youruser/rvc-studio/app.py worker
Restart=always
RestartSec=15

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now rvc-worker
journalctl -u rvc-worker -f
```

## 6. What exactly runs on your GPU

**Training job** — the worker executes, from the RVC repo root, the same
commands the official WebUI runs:

```
train/preprocess.py <dataset> <sr> 4 logs/<exp> False 3.7
train/dataset/extract_f0.py cuda 1 0 <gpu> logs/<exp> True        # rmvpe on GPU
train/dataset/extract_hubert_feature.py cuda:<gpu> 1 0 <gpu> logs/<exp> v2 True
train/train.py -e <exp> -sr <sr> -f0 1 -bs <batch> -g <gpu> \
    -te <epochs> -se <save_every> -pg/-pd assets/pretrained_v2/f0*.pth \
    -l 1 -c 0 -sw 1 -v v2        # env RVC_CUDA_GRAPH=0, like the WebUI
train/train_index.py <exp> v2 assets/indices <n_cpu> auto
```

plus the filelist/config preparation the WebUI does in
`run_train_model`. Progress comes from parsing the stage logs (batch
counters `进度：x/y` and epoch lines `轮次：N`), so every percentage the UI
shows corresponds to real work.

**Conversion job** — `infer/cli.py` with the job's weights/index/input; in
music mode also `python -m tools.pymss.cli infer <model> -i … -o …` and a
numpy remix of converted vocals + original instrumental.

**Cancel** — the worker polls the control site at every progress report
(~2 s during stages, every epoch during training); a user cancel kills the
whole process tree and the job closes as *canceled*.

## 7. Multiple GPUs / multiple workers

Run one daemon per GPU (`--gpu 0`, `--gpu 1`, …). Claims are atomic, so two
workers never take the same job. Each appears separately in the dashboard
heartbeat list.

## 8. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `claim failed: 401` | wrong `worker_key`; fix and restart |
| `control server not reachable` | network/DNS, or the site is sleeping on a free plan — the worker retries every 10 s |
| training OOM | lower batch size (6/4), or close other GPU processes |
| `separation produced no vocals stem` | PyMSS weights missing → re-run the `pymss_weights` download; or the model name is invalid |
| `pretrained base models missing` | re-run the `pretrained_v2` download; training will otherwise start from scratch and need far more epochs |
| job times out | raise `--timeout` (default 6 h) for very long trainings |
| conversion has no index applied | model trained without index or index-rate set to 0 — expected |
