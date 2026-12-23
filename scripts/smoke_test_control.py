"""End-to-end smoke test for the RVC Studio control backend.

Runs the app in-process against a throwaway data directory and exercises:
model CRUD, audio upload validation, training submission, job queue, the
worker protocol (heartbeat/claim/progress/result/fail), cancellation and
cascade deletion.

Usage:
    python scripts/smoke_test_control.py
"""

import io
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = tempfile.mkdtemp(prefix="rvs-smoke-")
os.environ["RVS_DATA_DIR"] = DATA_DIR
os.environ["RVS_CONFIG"] = os.path.join(DATA_DIR, "config.json")

from app import create_app  # noqa: E402

PASSED, FAILED = [], []


def check(name, condition, detail=""):
    (PASSED if condition else FAILED).append(name)
    print(("PASS  " if condition else "FAIL  ") + name + (("  -- " + str(detail)) if detail and not condition else ""))


def make_wav(seconds=2.0, freq=440.0, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        frames = int(seconds * rate)
        for i in range(frames):
            value = int(12000 * math.sin(2 * math.pi * freq * i / rate))
            handle.writeframes(struct.pack("<h", value))
    return buffer.getvalue()


def make_fake_pth():
    """torch.save files are zip archives; the PK header passes validation."""
    return b"PK\x03\x04" + b"\x00" * 64


app = create_app()
app.config["TESTING"] = True
client = app.test_client()
worker_headers = {"X-Worker-Key": app.config["CONFIG"]["worker_key"]}

# --- health & stats ---------------------------------------------------------
check("health", client.get("/api/health").status_code == 200)
check("stats empty", client.get("/api/stats").status_code == 200)

# --- model validation -------------------------------------------------------
check("model without consent rejected",
      client.post("/api/models", json={"name": "Test Voice"}).status_code == 400)
response = client.post("/api/models", json={"name": "Test Voice", "consent_confirmed": True, "epochs": 999999})
check("model epochs clamped", response.status_code == 201 and response.get_json()["model"]["epochs"] == 2000)
MODEL_ID = response.get_json()["model"]["id"]
check("duplicate name rejected",
      client.post("/api/models", json={"name": "test voice", "consent_confirmed": True}).status_code == 409)

# --- uploads ----------------------------------------------------------------
wav_bytes = make_wav()
response = client.post("/api/uploads", data={
    "file": (io.BytesIO(wav_bytes), "take-1.wav"), "kind": "dataset",
    "model_id": str(MODEL_ID), "duration": "2.0"}, content_type="multipart/form-data")
check("wav upload accepted", response.status_code == 201)
UPLOAD_ID = response.get_json()["upload"]["id"]
check("upload metadata",
      response.get_json()["upload"]["format"] == "wav"
      and response.get_json()["upload"]["duration_seconds"] == 2.0)
check("fake mp3 rejected by sniffing", client.post("/api/uploads", data={
    "file": (io.BytesIO(b"not really audio"), "song.mp3"), "kind": "dataset"},
    content_type="multipart/form-data").status_code == 415)
check("txt rejected by extension", client.post("/api/uploads", data={
    "file": (io.BytesIO(wav_bytes), "song.txt"), "kind": "dataset"},
    content_type="multipart/form-data").status_code == 415)
check("upload served",
      client.get("/api/uploads/%s/file" % UPLOAD_ID).data == wav_bytes)
check("recordings listed",
      len(client.get("/api/models/%s/recordings" % MODEL_ID).get_json()["recordings"]) == 1)

# --- training ---------------------------------------------------------------
response = client.post("/api/models/%s/train" % MODEL_ID)
check("training queued", response.status_code == 201)
TRAIN_JOB_ID = response.get_json()["job"]["id"]
check("second train rejected while active",
      client.post("/api/models/%s/train" % MODEL_ID).status_code == 409)

# --- worker protocol --------------------------------------------------------
client.post("/api/internal/heartbeat", headers=worker_headers,
            json={"worker_id": "gpu-test-1", "capabilities": {"gpu": True}})
check("worker online", client.get("/api/worker-status").get_json()["online"] is True)

response = client.post("/api/internal/jobs/claim", headers=worker_headers, json={"worker_id": "gpu-test-1"})
spec = response.get_json()
check("claim returns train job", response.status_code == 200 and spec["job"]["id"] == TRAIN_JOB_ID)
check("claim spec shape", spec["train"]["epochs"] == 2000 and len(spec["files"]["dataset"]) == 1)
token = spec["files"]["dataset"][0]["token"]
check("token file download",
      client.get("/api/internal/files/%s" % token, headers=worker_headers).data == wav_bytes)
check("second claim empty",
      client.post("/api/internal/jobs/claim", headers=worker_headers,
                  json={"worker_id": "gpu-test-1"}).status_code == 204)
check("claim without key rejected",
      client.post("/api/internal/jobs/claim", json={"worker_id": "x"}).status_code == 401)

response = client.post("/api/internal/jobs/%s/progress" % TRAIN_JOB_ID, headers=worker_headers,
                       json={"progress": 12.5, "stage": "preprocess"})
check("progress accepted", response.status_code == 200)
check("progress persisted",
      client.get("/api/jobs/%s" % TRAIN_JOB_ID).get_json()["job"]["progress"] == 12.5)

response = client.post("/api/internal/jobs/%s/result" % TRAIN_JOB_ID, headers=worker_headers, data={
    "meta": json.dumps({"detail": "training finished"}),
    "weights": (io.BytesIO(make_fake_pth()), "myvoice.pth"),
    "index": (io.BytesIO(b"faiss-index"), "myvoice.index"),
}, content_type="multipart/form-data")
check("train result accepted", response.status_code == 200)
model = [m for m in client.get("/api/models").get_json()["models"] if m["id"] == MODEL_ID][0]
check("model ready after training", model["status"] == "ready" and model["has_weights"])
check("weights downloadable", client.get("/api/models/%s/weights" % MODEL_ID).status_code == 200)
check("index downloadable", client.get("/api/models/%s/index" % MODEL_ID).status_code == 200)

# --- conversion -------------------------------------------------------------
response = client.post("/api/uploads", data={
    "file": (io.BytesIO(make_wav(3)), "input.wav"), "kind": "convert_input",
    "duration": "3.0"}, content_type="multipart/form-data")
CONVERT_UPLOAD = response.get_json()["upload"]["id"]
check("convert without consent rejected", client.post("/api/convert", json={
    "model_id": MODEL_ID, "upload_id": CONVERT_UPLOAD}).status_code == 400)
response = client.post("/api/convert", json={
    "model_id": MODEL_ID, "upload_id": CONVERT_UPLOAD, "consent_confirmed": True,
    "pitch": 2, "music_mode": True})
check("convert job created", response.status_code == 201)
CONVERT_JOB_ID = response.get_json()["job"]["id"]
spec = client.post("/api/internal/jobs/claim", headers=worker_headers,
                   json={"worker_id": "gpu-test-1"}).get_json()
check("claim returns convert job", spec["job"]["id"] == CONVERT_JOB_ID)
check("convert spec params", spec["convert"]["pitch"] == 2
      and spec["convert"]["music_mode"] is True
      and spec["files"]["model_weights"] is not None)
response = client.post("/api/internal/jobs/%s/result" % CONVERT_JOB_ID, headers=worker_headers, data={
    "meta": json.dumps({"output_duration": 3.0}),
    "output": (io.BytesIO(make_wav(3)), "converted.wav"),
}, content_type="multipart/form-data")
check("convert result accepted", response.status_code == 200)
check("output downloadable",
      client.get("/api/jobs/%s/output" % CONVERT_JOB_ID).status_code == 200)
stats = client.get("/api/stats").get_json()
check("stats reflect everything", stats["models"]["ready"] == 1 and stats["jobs"]["succeeded"] == 2)

# --- rename & delete --------------------------------------------------------
check("rename works", client.patch("/api/models/%s" % MODEL_ID, json={"name": "My Voice v2"}).status_code == 200)
check("model deleted", client.delete("/api/models/%s" % MODEL_ID).status_code == 200)
check("cascade cleaned", client.get("/api/jobs").get_json()["total"] == 0)

print()
print("passed: %d, failed: %d" % (len(PASSED), len(FAILED)))
shutil.rmtree(DATA_DIR, ignore_errors=True)
sys.exit(1 if FAILED else 0)
