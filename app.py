#!/usr/bin/env python3
"""RVC Studio — single-file application.

Everything Python lives here: the Flask control backend (PythonAnywhere)
AND the GPU worker daemon. The web UI stays in frontend/ (HTML/CSS/JS).

Commands
--------
    python app.py                          run the control server (dev)
    python app.py setup                    bootstrap config + self-test
                                           and print the PythonAnywhere
                                           WSGI snippet
    python app.py selftest [--url URL]     verify an installation
    python app.py check [--rvc-root PATH]  validate a GPU worker machine
    python app.py worker --control URL --worker-key KEY --rvc-root PATH
                                           start the GPU worker daemon

Configuration: instance/config.json (auto-created; see config.example.json)
Environment:   RVS_CONFIG, RVS_DATA_DIR, RVS_WORKER_KEY, RVS_SITE_KEY,
               RVS_PORT, RVS_DEBUG
"""

import argparse
import functools
import json
import math
import os
import platform
import random
import re
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import types

from datetime import datetime, timedelta, timezone
from pathlib import Path

from flask import (
    Blueprint,
    Flask,
    Response,
    current_app,
    g,
    jsonify,
    make_response,
    redirect,
    request,
    send_file,
    send_from_directory,
)

try:
    import requests  # only needed for worker mode and remote selftest
except ImportError:
    requests = None




# ============================================================
# SECTION: CONFIGURATION
# ============================================================

"""Configuration loading for the RVC Studio control backend.

The configuration lives in a JSON file (default: ``instance/config.json``).
On first start a config file with a freshly generated worker key is created
so local development works out of the box; production deployments are
expected to copy ``config.example.json`` and edit it.

Environment overrides:
    RVS_CONFIG       path to the config file
    RVS_DATA_DIR     storage root for uploads / artifacts
    RVS_WORKER_KEY   shared secret used by GPU workers
    RVS_SITE_KEY     optional access key for the web UI (empty = open)
"""


APP_ROOT = Path(__file__).resolve().parent

DEFAULTS = {
    # Root folder for all user data (relative paths resolve against APP_ROOT)
    "data_dir": "data",
    # Shared secret that GPU workers must present in the X-Worker-Key header.
    "worker_key": "",
    # Optional passcode for the web UI itself. Empty string = public site.
    "site_access_key": "",
    # Largest single upload accepted, in megabytes
    "max_upload_mb": 250,
    # Total storage budget for all user files, in megabytes
    "storage_quota_mb": 2048,
    # Worker considered offline when the last heartbeat is older than this
    "worker_offline_after_sec": 90,
    # A running job whose worker stops reporting progress is marked failed
    "job_stale_after_sec": 900,
    # Download tokens handed to workers stay valid for this long
    "token_ttl_sec": 7200,
    # Largest artifact a worker may upload back (weights / converted audio)
    "artifact_max_mb": 512,
}


def load_config() -> dict:
    """Load (and lazily create) the JSON config, applying env overrides."""
    config_path = Path(os.environ.get("RVS_CONFIG", APP_ROOT / "instance" / "config.json"))
    data = dict(DEFAULTS)

    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as handle:
            stored = json.load(handle)
        data.update({key: value for key, value in stored.items() if key in DEFAULTS})
    else:
        # First run: persist defaults plus a random worker key.
        data["worker_key"] = secrets.token_urlsafe(32)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
        print("rvc-studio: created %s (worker key: %s)" % (config_path, data["worker_key"]))

    # Environment overrides win over the file.
    if os.environ.get("RVS_DATA_DIR"):
        data["data_dir"] = os.environ["RVS_DATA_DIR"]
    if os.environ.get("RVS_WORKER_KEY"):
        data["worker_key"] = os.environ["RVS_WORKER_KEY"]
    if os.environ.get("RVS_SITE_KEY"):
        data["site_access_key"] = os.environ["RVS_SITE_KEY"]

    data_dir = Path(data["data_dir"])
    if not data_dir.is_absolute():
        data_dir = APP_ROOT / data_dir
    data["data_dir"] = str(data_dir)
    data["config_path"] = str(config_path)
    return data



# ============================================================
# SECTION: DATABASE
# ============================================================

"""SQLite persistence layer for the control backend.

The database is a single ``studio.db`` file inside the configured data
directory. Every request gets its own connection (stored on ``flask.g``);
writes go through :func:`execute` which serialises access with a process
lock and relies on ``BEGIN IMMEDIATE`` + busy timeout for cross-process
safety (PythonAnywhere runs several WSGI workers).
"""


_WRITE_LOCK = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    description TEXT NOT NULL DEFAULT '',
    sample_rate TEXT NOT NULL DEFAULT '48k',
    version TEXT NOT NULL DEFAULT 'v2',
    epochs INTEGER NOT NULL DEFAULT 200,
    batch_size INTEGER NOT NULL DEFAULT 8,
    f0_method TEXT NOT NULL DEFAULT 'rmvpe',
    save_every_epochs INTEGER NOT NULL DEFAULT 50,
    status TEXT NOT NULL DEFAULT 'draft',
    consent_confirmed INTEGER NOT NULL DEFAULT 0,
    consent_note TEXT NOT NULL DEFAULT '',
    dataset_minutes REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    trained_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS uploads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    original_name TEXT NOT NULL,
    stored_name TEXT NOT NULL,
    format TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    duration_seconds REAL,
    model_id INTEGER REFERENCES models(id) ON DELETE SET NULL,
    job_id INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    type TEXT NOT NULL,
    model_id INTEGER REFERENCES models(id) ON DELETE CASCADE,
    upload_id INTEGER REFERENCES uploads(id) ON DELETE SET NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    progress REAL NOT NULL DEFAULT 0,
    stage TEXT NOT NULL DEFAULT '',
    detail TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    worker_id TEXT,
    output_upload_id INTEGER,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    heartbeat_at TEXT
);

CREATE TABLE IF NOT EXISTS workers (
    worker_id TEXT PRIMARY KEY,
    last_seen TEXT NOT NULL,
    capabilities_json TEXT NOT NULL DEFAULT '{}',
    current_job_id INTEGER,
    active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS file_tokens (
    token TEXT PRIMARY KEY,
    job_id INTEGER NOT NULL,
    upload_id INTEGER NOT NULL,
    expires_at TEXT NOT NULL
);
"""


def utcnow() -> str:
    """ISO-8601 UTC timestamp with seconds precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(current_app.config["DB_PATH"], timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=15000")
    return connection


def get_db() -> sqlite3.Connection:
    """Connection for the current request (created lazily)."""
    if "db" not in g:
        g.db = _connect()
    return g.db


def close_db(_error=None):
    connection = g.pop("db", None)
    if connection is not None:
        connection.close()


def query(sql: str, args=()) -> list:
    """Run a read-only query and return all rows."""
    return get_db().execute(sql, args).fetchall()


def query_one(sql: str, args=()):
    return get_db().execute(sql, args).fetchone()


def execute(sql: str, args=()) -> int:
    """Run a write statement inside the process lock and commit."""
    connection = get_db()
    with _WRITE_LOCK:
        cursor = connection.execute(sql, args)
        connection.commit()
        return cursor.lastrowid


def transaction():
    """Context manager for multi-statement writes.

    Usage::

        with transaction() as conn:
            conn.execute(...)
    """
    return _Transaction(_WRITE_LOCK)


class _Transaction:
    def __init__(self, lock):
        self._lock = lock
        self._connection = None

    def __enter__(self):
        self._connection = get_db()
        self._lock.acquire()
        self._connection.execute("BEGIN IMMEDIATE")
        return self._connection

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None:
                self._connection.commit()
            else:
                self._connection.rollback()
        finally:
            self._lock.release()
        return False


def init_db(app) -> None:
    """Create the data directory, database file and schema."""
    db_path = Path(app.config["DATA_DIR"]) / "studio.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    app.config["DB_PATH"] = str(db_path)
    connection = sqlite3.connect(str(db_path), timeout=15)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        with _WRITE_LOCK:
            connection.executescript(SCHEMA)
            if connection.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 0:
                connection.execute("INSERT INTO schema_version (version) VALUES (1)")
            connection.commit()
    finally:
        connection.close()



# ============================================================
# SECTION: INPUT VALIDATION
# ============================================================

"""Audio upload validation helpers.

Only WAV, MP3 and FLAC are accepted, both by extension and by sniffing the
first bytes of the file. This keeps mismatches and disguised payloads out
of the dataset and the conversion studio.
"""

ALLOWED_EXTENSIONS = {"wav", "mp3", "flac"}

# Number of bytes needed to make a reliable format decision.
SNIFF_LENGTH = 16


def file_extension(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def is_allowed_filename(filename: str) -> bool:
    return file_extension(filename) in ALLOWED_EXTENSIONS


def sniff_format(head: bytes) -> str:
    """Return 'wav' | 'mp3' | 'flac' for known headers, else ''."""
    if len(head) >= 12 and head[0:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if len(head) >= 4 and head[0:4] == b"fLaC":
        return "flac"
    if len(head) >= 3 and head[0:3] == b"ID3":
        return "mp3"
    # Raw MPEG audio frame sync (versions 1/2/2.5, layer III/II).
    if len(head) >= 2:
        first, second = head[0], head[1]
        if first == 0xFF and (second & 0xE0) == 0xE0 and (second & 0x06) != 0:
            return "mp3"
    return ""


def sniff_is_torch_checkpoint(head: bytes) -> bool:
    """RVC .pth weights are torch.save zip archives."""
    return len(head) >= 4 and head[0:4] == b"PK\x03\x04"


def sniff_output_format(head: bytes) -> str:
    """Accept any of the supported audio formats for worker results."""
    return sniff_format(head)


def display_name(filename: str, max_length: int = 80) -> str:
    """Sanitised human-readable name (never used as a path)."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    name = name.strip().strip(".")
    if len(name) > max_length:
        stem = name[: max_length - 8]
        suffix = name.rsplit(".", 1)[-1] if "." in name else ""
        name = stem + "..." + ("." + suffix if suffix else "")
    return name or "unnamed"



# ============================================================
# SECTION: FILE STORAGE
# ============================================================

"""File storage: on-disk layout and quota accounting.

Layout under the configured data directory::

    data/
    ├── studio.db          SQLite database
    ├── uploads/           every stored file, server-generated names
    └── tmp/               scratch space for streaming large uploads in

Quota is tracked from the ``uploads`` table (each row stores the exact
file size), so usage queries stay cheap regardless of file count.
"""


def ensure_layout(app) -> None:
    for name in ("uploads", "tmp"):
        Path(app.config["DATA_DIR"], name).mkdir(parents=True, exist_ok=True)


def uploads_dir(app) -> Path:
    return Path(app.config["DATA_DIR"]) / "uploads"


def tmp_dir(app) -> Path:
    return Path(app.config["DATA_DIR"]) / "tmp"


def new_stored_name(extension: str) -> str:
    """Collision-free on-disk name; the extension is sanitised."""
    extension = "".join(ch for ch in extension.lower() if ch.isalnum())[:8]
    stem = secrets.token_hex(16)
    return f"{stem}.{extension}" if extension else stem


def stored_path(app, stored_name: str) -> Path:
    """Absolute path of a stored file; rejects anything that escapes."""
    candidate = (uploads_dir(app) / stored_name).resolve()
    if uploads_dir(app).resolve() not in candidate.parents:
        raise ValueError("path traversal rejected")
    return candidate


def quota_state(db, config) -> dict:
    """Current storage usage and remaining budget."""
    row = db.execute(
        "SELECT COALESCE(SUM(size_bytes), 0) AS total FROM uploads"
    ).fetchone()
    by_kind = {
        row2["kind"]: row2["bytes"]
        for row2 in db.execute(
            "SELECT kind, COALESCE(SUM(size_bytes), 0) AS bytes FROM uploads GROUP BY kind"
        )
    }
    total = row["total"]
    quota = config["storage_quota_mb"] * 1024 * 1024
    return {
        "used_bytes": total,
        "quota_bytes": quota,
        "free_bytes": max(quota - total, 0),
        "usage_ratio": (total / quota) if quota else 0,
        "by_kind": {
            key: value
            for key, value in by_kind.items()
        },
    }



# ============================================================
# SECTION: SECURITY
# ============================================================

"""Authentication helpers.

Two separate trust domains:

* GPU workers authenticate with the long ``worker_key`` shared secret
  (``X-Worker-Key`` header) against the ``/api/internal/*`` surface.
* The web UI itself can optionally be protected by a passcode
  (``site_access_key``). When set, browsers must send it as the
  ``X-Site-Key`` header or in the ``rvs_site_key`` cookie.
"""


def worker_authorized() -> bool:
    key = request.headers.get("X-Worker-Key", "")
    expected = current_app.config["CONFIG"]["worker_key"]
    return bool(expected) and key == expected


def require_worker_key(view):
    """Guard for internal endpoints used by the AI worker daemon."""

    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if not worker_authorized():
            return jsonify({"error": "invalid or missing worker key"}), 401
        return view(*args, **kwargs)

    return wrapped


def site_authorized() -> bool:
    expected = current_app.config["CONFIG"].get("site_access_key") or ""
    if not expected:
        return True
    supplied = request.headers.get("X-Site-Key", "") or request.cookies.get(
        "rvs_site_key", ""
    )
    return supplied == expected


def guard_site_access():
    """before_request hook: enforce the optional site passcode."""
    path = request.path
    # Internal endpoints authenticate with the worker key instead.
    if path.startswith("/api/internal"):
        return None
    # The login exchange itself and static assets must stay reachable.
    if path.startswith("/api/auth") or path.startswith("/assets/") or path == "/login":
        return None
    if site_authorized():
        return None
    if path.startswith("/api/"):
        return jsonify({"error": "site key required", "auth_required": True}), 401
    return redirect("/login")


def validate_site_key(candidate: str) -> bool:
    expected = current_app.config["CONFIG"].get("site_access_key") or ""
    return bool(expected) and candidate == expected



# ============================================================
# SECTION: JOB ENGINE
# ============================================================

"""Job engine: queue, atomic claim, progress, results and recovery.

GPU workers never receive pushes. They poll ``POST /api/internal/jobs/claim``
which atomically moves the oldest queued job to ``running`` and hands back a
job spec plus single-job download tokens. While a job runs, the worker POSTs
progress updates; the response tells it whether the user requested a cancel.
When finished, the worker uploads artifacts (trained weights / converted
audio) as a multipart POST.

Everything here is real state: no progress value is ever synthesised, jobs
simply stay queued while no GPU worker is connected.
"""


ACTIVE_STATUSES = ("queued", "running")


def create_job(job_type: str, model_id, upload_id, params: dict) -> dict:
    """Insert a queued job and return it as a dict."""
    job_id = None
    with transaction() as conn:
        cursor = conn.execute(
            """
            INSERT INTO jobs (type, model_id, upload_id, status, params_json, created_at)
            VALUES (?, ?, ?, 'queued', ?, ?)
            """,
            (job_type, model_id, upload_id, json.dumps(params), utcnow()),
        )
        job_id = cursor.lastrowid
    return job_dict(query_one("SELECT * FROM jobs WHERE id = ?", (job_id,)))


def job_dict(row) -> dict:
    if row is None:
        return None
    data = dict(row)
    data["params"] = json.loads(data.pop("params_json") or "{}")
    return data


def active_job_for_model(model_id: int):
    row = query_one(
        "SELECT * FROM jobs WHERE model_id = ? AND status IN ('queued', 'running') "
        "ORDER BY id DESC LIMIT 1",
        (model_id,),
    )
    return job_dict(row)


def _issue_tokens(conn, job_id: int, upload_ids: list) -> list:
    """Create download tokens for the files a job needs. Called inside claim."""
    expires = (datetime.now(timezone.utc) + timedelta(hours=2)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    entries = []
    for upload_id in upload_ids:
        upload = conn.execute(
            "SELECT * FROM uploads WHERE id = ?", (upload_id,)
        ).fetchone()
        if upload is None:
            continue
        token = secrets.token_urlsafe(24)
        conn.execute(
            "INSERT INTO file_tokens (token, job_id, upload_id, expires_at) "
            "VALUES (?, ?, ?, ?)",
            (token, job_id, upload_id, expires),
        )
        entries.append(
            {
                "upload_id": upload_id,
                "token": token,
                "filename": upload["original_name"],
                "size_bytes": upload["size_bytes"],
            }
        )
    return entries


def _artifact_upload_id(model_id: int, kind: str):
    row = query_one(
        "SELECT id FROM uploads WHERE model_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
        (model_id, kind),
    )
    return row["id"] if row else None


def claim_next_job(app, worker_id: str) -> dict:
    """Atomically hand the oldest queued job to a worker (or None)."""
    with transaction() as conn:
        job = conn.execute(
            "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at, id LIMIT 1"
        ).fetchone()
        if job is None:
            return None
        conn.execute(
            "UPDATE jobs SET status = 'running', worker_id = ?, started_at = ?, "
            "heartbeat_at = ?, stage = 'starting', progress = 1, detail = '' WHERE id = ?",
            (worker_id, utcnow(), utcnow(), job["id"]),
        )
        job = dict(job)
        job.update({"status": "running", "worker_id": worker_id})
        params = json.loads(job["params_json"] or "{}")

        model = (
            conn.execute("SELECT * FROM models WHERE id = ?", (job["model_id"],)).fetchone()
            if job["model_id"]
            else None
        )
        if model is not None and job["type"] == "train":
            conn.execute(
                "UPDATE models SET status = 'training', updated_at = ? WHERE id = ?",
                (utcnow(), model["id"]),
            )

        spec = {"job": {"id": job["id"], "type": job["type"], "created_at": job["created_at"]}}

        if job["type"] == "train":
            dataset_ids = [
                row["id"]
                for row in conn.execute(
                    "SELECT id FROM uploads WHERE model_id = ? AND kind = 'dataset' "
                    "ORDER BY id",
                    (job["model_id"],),
                )
            ]
            spec["train"] = {
                "model_id": model["id"],
                "name": model["name"],
                "sample_rate": model["sample_rate"],
                "version": model["version"],
                "epochs": params.get("epochs", model["epochs"]),
                "batch_size": params.get("batch_size", model["batch_size"]),
                "f0_method": params.get("f0_method", model["f0_method"]),
                "save_every_epochs": params.get(
                    "save_every_epochs", model["save_every_epochs"]
                ),
                "exp_name": "rvcstudio_m%s_j%s" % (model["id"], job["id"]),
            }
            spec["files"] = {"dataset": _issue_tokens(conn, job["id"], dataset_ids)}
        else:
            weights_id = _artifact_upload_id(job["model_id"], "model_weights")
            index_id = _artifact_upload_id(job["model_id"], "model_index")
            spec["convert"] = {
                "model_id": model["id"],
                "name": model["name"],
                "pitch": params.get("pitch", 0),
                "f0_method": params.get("f0_method", "rmvpe"),
                "index_rate": params.get("index_rate", 0.75),
                "rms_mix_rate": params.get("rms_mix_rate", 0.25),
                "protect": params.get("protect", 0.33),
                "music_mode": bool(params.get("music_mode", False)),
                "separation_model": params.get("separation_model", ""),
                "output_format": params.get("output_format", "wav"),
            }
            spec["files"] = {
                "model_weights": (
                    _issue_tokens(conn, job["id"], [weights_id])[0] if weights_id else None
                ),
                "model_index": (
                    _issue_tokens(conn, job["id"], [index_id])[0] if index_id else None
                ),
                "input_audio": _issue_tokens(conn, job["id"], [job["upload_id"]])[0]
                if job["upload_id"]
                else None,
            }
        return spec


def update_progress(app, job_id: int, payload: dict) -> dict:
    """Record a progress heartbeat from a worker; report cancel requests."""
    progress = payload.get("progress")
    fields = ["heartbeat_at = ?", "detail = ?"]
    args = [utcnow(), str(payload.get("detail", ""))[:2000]]
    if payload.get("stage"):
        fields.append("stage = ?")
        args.append(str(payload["stage"])[:120])
    if isinstance(progress, (int, float)):
        fields.append("progress = ?")
        args.append(min(max(float(progress), 0.0), 100.0))
    args.append(job_id)
    execute("UPDATE jobs SET %s WHERE id = ?" % ", ".join(fields), args)
    job = query_one("SELECT cancel_requested, worker_id FROM jobs WHERE id = ?", (job_id,))
    if job is None:
        return {"cancel_requested": False}
    return {"cancel_requested": bool(job["cancel_requested"])}


def clear_tokens(job_id: int) -> None:
    execute("DELETE FROM file_tokens WHERE job_id = ?", (job_id,))


def finish_job_success(app, job_id: int, meta: dict, saved: list) -> dict:
    """Mark a job succeeded after the worker uploaded its artifacts.

    ``saved`` is a list of dicts: {kind, upload_id, size_bytes, duration_seconds}.
    """
    job = query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if job is None or job["status"] not in ("running", "queued"):
        return {"error": "job not running"}

    output_upload_id = None
    weights_id = None
    index_id = None
    with transaction() as conn:
        for item in saved:
            if item["kind"] == "output":
                output_upload_id = item["upload_id"]
            elif item["kind"] == "model_weights":
                weights_id = item["upload_id"]
            elif item["kind"] == "model_index":
                index_id = item["upload_id"]
        updates = {
            "status": "succeeded",
            "progress": 100.0,
            "stage": "done",
            "finished_at": utcnow(),
            "heartbeat_at": utcnow(),
            "output_upload_id": output_upload_id,
            "error": None,
        }
        if meta.get("detail"):
            updates["detail"] = str(meta["detail"])[:2000]
        set_sql = ", ".join("%s = ?" % key for key in updates)
        args = list(updates.values()) + [job_id]
        conn.execute("UPDATE jobs SET %s WHERE id = ?" % set_sql, args)

        if job["type"] == "train" and job["model_id"]:
            # Drop previous artifacts of a retrain once new ones arrived.
            conn.execute(
                "DELETE FROM uploads WHERE model_id = ? AND kind IN "
                "('model_weights', 'model_index') AND id NOT IN (?, ?)",
                (job["model_id"], weights_id or -1, index_id or -1),
            )
            dataset_minutes = conn.execute(
                "SELECT COALESCE(SUM(duration_seconds), 0) AS seconds FROM uploads "
                "WHERE model_id = ? AND kind = 'dataset'",
                (job["model_id"],),
            ).fetchone()["seconds"] / 60.0
            conn.execute(
                "UPDATE models SET status = 'ready', trained_at = ?, updated_at = ?, "
                "dataset_minutes = ? WHERE id = ?",
                (utcnow(), utcnow(), round(dataset_minutes, 2), job["model_id"]),
            )
        conn.execute("UPDATE workers SET current_job_id = NULL WHERE current_job_id = ?", (job_id,))
        conn.execute("DELETE FROM file_tokens WHERE job_id = ?", (job_id,))
    return {"ok": True}


def fail_job(app, job_id: int, error: str, status="failed") -> dict:
    job = query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if job is None:
        return {"error": "not found"}
    with transaction() as conn:
        conn.execute(
            "UPDATE jobs SET status = ?, error = ?, finished_at = ?, heartbeat_at = ? WHERE id = ?",
            (status, str(error)[:4000], utcnow(), utcnow(), job_id),
        )
        if job["type"] == "train" and job["model_id"]:
            # Only fall back to 'failed' (not 'ready') if no usable weights exist yet.
            has_weights = conn.execute(
                "SELECT COUNT(*) AS n FROM uploads WHERE model_id = ? AND kind = 'model_weights'",
                (job["model_id"],),
            ).fetchone()["n"]
            conn.execute(
                "UPDATE models SET status = ?, updated_at = ? WHERE id = ?",
                ("ready" if has_weights else status, utcnow(), job["model_id"]),
            )
        conn.execute("UPDATE workers SET current_job_id = NULL WHERE current_job_id = ?", (job_id,))
        conn.execute("DELETE FROM file_tokens WHERE job_id = ?", (job_id,))
    return {"ok": True}


def request_cancel(job_id: int) -> dict:
    """User-side cancel: queued jobs die instantly, running ones via the worker."""
    job = query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if job is None:
        return {"error": "not found"}
    if job["status"] == "queued":
        with transaction() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'canceled', finished_at = ?, stage = 'canceled', "
                "detail = 'canceled before a worker picked it up' WHERE id = ?",
                (utcnow(), job_id),
            )
            if job["type"] == "train" and job["model_id"]:
                has_weights = conn.execute(
                    "SELECT COUNT(*) AS n FROM uploads WHERE model_id = ? AND kind = 'model_weights'",
                    (job["model_id"],),
                ).fetchone()["n"]
                conn.execute(
                    "UPDATE models SET status = ?, updated_at = ? WHERE id = ?",
                    ("ready" if has_weights else "draft", utcnow(), job["model_id"]),
                )
        return {"ok": True, "status": "canceled"}
    if job["status"] == "running":
        execute("UPDATE jobs SET cancel_requested = 1 WHERE id = ?", (job_id,))
        return {"ok": True, "status": "cancel_requested"}
    return {"error": "job is not active"}


def acknowledge_canceled(app, job_id: int) -> dict:
    """Worker confirmed the cancel; close the job out."""
    return fail_job(app, job_id, "canceled by user", status="canceled")


def reap_stale_jobs(app) -> int:
    """Fail running jobs whose worker stopped reporting progress.

    Called lazily from read endpoints; also restores models stuck in
    'queued'/'training' when no worker has been seen for a long time.
    """
    threshold = app.config["STALE_JOB_SEC"]
    cutoff = (datetime.now(timezone.utc) - timedelta(seconds=threshold)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    stale = [
        row["id"]
        for row in query(
            "SELECT id FROM jobs WHERE status = 'running' AND "
            "(heartbeat_at IS NULL OR heartbeat_at < ?) AND started_at < ?",
            (cutoff, cutoff),
        )
    ]
    for job_id in stale:
        fail_job(app, job_id, "worker stopped reporting progress (job timed out)")
    return len(stale)



# ============================================================
# SECTION: STATIC PAGES
# ============================================================

"""Static frontend: one self-contained index.html (single-page app).

The whole UI — HTML, CSS and JS — lives in frontend/index.html. It is
served for every page route; the client-side router inside the file picks
the view from the path (/models) or hash (#/models), so old links and
bookmarks keep working.
"""


pages_bp = Blueprint("pages", __name__)

FRONTEND = APP_ROOT / "frontend"
SINGLE_PAGE = "index.html"


def _serve_single_page():
    return send_from_directory(FRONTEND, SINGLE_PAGE)


for _route, _endpoint in {
    "/": "page_root",
    "/models": "page_models",
    "/studio": "page_studio",
    "/uploads": "page_uploads",
    "/history": "page_history",
    "/login": "page_login",
}.items():
    pages_bp.add_url_rule(
        _route, endpoint=_endpoint, view_func=_serve_single_page, methods=["GET"]
    )



# ============================================================
# SECTION: AUTH + DASHBOARD
# ============================================================

"""Site passcode exchange (only active when site_access_key is configured)."""


auth_bp = Blueprint("api_auth", __name__, url_prefix="/api/auth")


@auth_bp.post("/login")
def login():
    payload = request.get_json(silent=True) or {}
    candidate = str(payload.get("key", ""))
    if not validate_site_key(candidate):
        return jsonify({"error": "invalid key"}), 401
    response = make_response(jsonify({"ok": True}))
    response.set_cookie(
        "rvs_site_key", candidate, httponly=True, samesite="Lax", max_age=30 * 86400
    )
    return response


@auth_bp.post("/logout")
def logout():
    response = make_response(jsonify({"ok": True}))
    response.delete_cookie("rvs_site_key")
    return response


@auth_bp.get("/status")
def status():
    protected = bool(current_app.config["CONFIG"].get("site_access_key"))
    return jsonify({"protected": protected})


"""Dashboard aggregates: stats, worker status, health.

Stale jobs are reaped lazily on each read so no background threads are
needed (PythonAnywhere web workers must stay request-scoped).
"""


dashboard_bp = Blueprint("api_dashboard", __name__, url_prefix="/api")


def _parse_time(value):
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def worker_status() -> dict:
    threshold = current_app.config["WORKER_OFFLINE_SEC"]
    row = query_one(
        "SELECT * FROM workers WHERE active = 1 ORDER BY last_seen DESC LIMIT 1"
    )
    if row is None:
        return {
            "online": False,
            "worker_id": None,
            "last_seen": None,
            "seconds_since_seen": None,
            "capabilities": {},
            "current_job_id": None,
        }
    seen = _parse_time(row["last_seen"])
    seconds = (datetime.now(timezone.utc) - seen).total_seconds() if seen else None
    capabilities = json.loads(row["capabilities_json"] or "{}")
    return {
        "online": seconds is not None and seconds <= threshold,
        "worker_id": row["worker_id"],
        "last_seen": row["last_seen"],
        "seconds_since_seen": int(seconds) if seconds is not None else None,
        "capabilities": capabilities,
        "current_job_id": row["current_job_id"],
    }


def _serialize_upload(row, with_model=False) -> dict:
    data = {
        "id": row["id"],
        "kind": row["kind"],
        "original_name": row["original_name"],
        "format": row["format"],
        "size_bytes": row["size_bytes"],
        "duration_seconds": row["duration_seconds"],
        "model_id": row["model_id"],
        "job_id": row["job_id"],
        "created_at": row["created_at"],
        "url": "/api/uploads/%s/file" % row["id"],
    }
    if with_model and row["model_id"]:
        model = query_one("SELECT name FROM models WHERE id = ?", (row["model_id"],))
        data["model_name"] = model["name"] if model else None
    return data


def serialize_job(row) -> dict:

    data = job_dict(row)
    if data is None:
        return None
    model = (
        query_one("SELECT name FROM models WHERE id = ?", (data["model_id"],))
        if data["model_id"]
        else None
    )
    data["model_name"] = model["name"] if model else None
    if data["upload_id"]:
        upload = query_one(
            "SELECT original_name, duration_seconds FROM uploads WHERE id = ?",
            (data["upload_id"],),
        )
        if upload:
            data["input_name"] = upload["original_name"]
            data["input_duration"] = upload["duration_seconds"]
    if data["output_upload_id"]:
        upload = query_one(
            "SELECT original_name, size_bytes, duration_seconds FROM uploads WHERE id = ?",
            (data["output_upload_id"],),
        )
        if upload:
            data["output_name"] = upload["original_name"]
            data["output_size_bytes"] = upload["size_bytes"]
            data["output_duration"] = upload["duration_seconds"]
            data["output_url"] = "/api/jobs/%s/output" % data["id"]
    return data


@dashboard_bp.get("/health")
def health():
    return jsonify({"status": "ok", "service": "rvc-studio-control", "time": utcnow()})


@dashboard_bp.get("/worker-status")
def worker_status_endpoint():
    return jsonify(worker_status())


@dashboard_bp.get("/stats")
def stats():
    job_engine.reap_stale_jobs(current_app)

    config = current_app.config["CONFIG"]
    quota = storage.quota_state(get_db(), config)

    models = {
        "total": query_one("SELECT COUNT(*) AS n FROM models")["n"],
        "ready": query_one("SELECT COUNT(*) AS n FROM models WHERE status = 'ready'")["n"],
        "in_progress": query_one(
            "SELECT COUNT(*) AS n FROM models WHERE status IN ('queued', 'training')"
        )["n"],
        "failed": query_one("SELECT COUNT(*) AS n FROM models WHERE status = 'failed'")["n"],
    }

    uploads_total = query_one(
        "SELECT COUNT(*) AS n, COALESCE(SUM(size_bytes), 0) AS bytes FROM uploads "
        "WHERE kind IN ('dataset', 'convert_input')"
    )
    uploads = {"count": uploads_total["n"], "total_bytes": uploads_total["bytes"]}

    jobs_stats = query_one(
        "SELECT COUNT(*) AS total, "
        "SUM(CASE WHEN status = 'succeeded' THEN 1 ELSE 0 END) AS succeeded, "
        "SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed, "
        "SUM(CASE WHEN status IN ('queued', 'running') THEN 1 ELSE 0 END) AS active "
        "FROM jobs"
    )
    total_jobs = jobs_stats["total"] or 0
    succeeded = jobs_stats["succeeded"] or 0
    jobs = {
        "total": total_jobs,
        "succeeded": succeeded,
        "failed": jobs_stats["failed"] or 0,
        "active": jobs_stats["active"] or 0,
        "queued": query_one("SELECT COUNT(*) AS n FROM jobs WHERE status = 'queued'")["n"],
        "running": query_one("SELECT COUNT(*) AS n FROM jobs WHERE status = 'running'")["n"],
        "success_rate": round(100.0 * succeeded / total_jobs, 1) if total_jobs else None,
    }

    # Jobs per day for the last 14 days (drives the dashboard activity chart).
    per_day = {day: {"train": 0, "convert": 0} for day in _recent_days(14)}
    for row in query(
        "SELECT created_at, type FROM jobs WHERE created_at >= ?",
        ((datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ"),),
    ):
        day = (row["created_at"] or "")[:10]
        if day in per_day and row["type"] in ("train", "convert"):
            per_day[day][row["type"]] += 1

    active_training = query_one(
        "SELECT * FROM jobs WHERE type = 'train' AND status IN ('queued', 'running') "
        "ORDER BY created_at DESC LIMIT 1"
    )
    last_training = query_one(
        "SELECT * FROM jobs WHERE type = 'train' ORDER BY id DESC LIMIT 1"
    )

    recent_jobs = [
        serialize_job(row)
        for row in query(
            "SELECT * FROM jobs WHERE type = 'convert' ORDER BY id DESC LIMIT 8"
        )
    ]
    recent_uploads = [
        _serialize_upload(row, with_model=True)
        for row in query(
            "SELECT * FROM uploads WHERE kind IN ('dataset', 'convert_input') "
            "ORDER BY id DESC LIMIT 6"
        )
    ]

    return jsonify(
        {
            "models": models,
            "uploads": uploads,
            "jobs": jobs,
            "storage": quota,
            "activity": [
                {"day": day, "train": counts["train"], "convert": counts["convert"]}
                for day, counts in sorted(per_day.items())
            ],
            "training": {
                "active": serialize_job(active_training) if active_training else None,
                "last": serialize_job(last_training) if last_training else None,
            },
            "recent_jobs": recent_jobs,
            "recent_uploads": recent_uploads,
            "worker": worker_status(),
            "generated_at": utcnow(),
        }
    )


def _recent_days(count: int) -> list:
    today = datetime.now(timezone.utc).date()
    return [(today - timedelta(days=offset)).isoformat() for offset in range(count - 1, -1, -1)]



# ============================================================
# SECTION: VOICE MODEL API
# ============================================================

"""Voice model CRUD, dataset management and training submission."""


models_bp = Blueprint("api_models", __name__, url_prefix="/api/models")

SAMPLE_RATES = ("40k", "48k")
F0_METHODS = ("rmvpe", "pm")
STATUSES = ("draft", "queued", "training", "ready", "failed")


def serialize_model(row) -> dict:
    data = dict(row)
    data["consent_confirmed"] = bool(data["consent_confirmed"])
    dataset = query_one(
        "SELECT COUNT(*) AS n, COALESCE(SUM(duration_seconds), 0) AS seconds "
        "FROM uploads WHERE model_id = ? AND kind = 'dataset'",
        (data["id"],),
    )
    data["dataset_files"] = dataset["n"]
    data["dataset_minutes"] = (
        round(dataset["seconds"] / 60.0, 2) if dataset["seconds"] else 0.0
    )
    weights = query_one(
        "SELECT id, original_name, size_bytes, created_at FROM uploads "
        "WHERE model_id = ? AND kind = 'model_weights' ORDER BY id DESC LIMIT 1",
        (data["id"],),
    )
    index = query_one(
        "SELECT id, original_name, size_bytes FROM uploads "
        "WHERE model_id = ? AND kind = 'model_index' ORDER BY id DESC LIMIT 1",
        (data["id"],),
    )
    data["has_weights"] = weights is not None
    data["weights"] = dict(weights) if weights else None
    data["has_index"] = index is not None
    data["index"] = dict(index) if index else None
    if weights:
        data["weights_url"] = "/api/models/%s/weights" % data["id"]
    if index:
        data["index_url"] = "/api/models/%s/index" % data["id"]
    active = job_engine.active_job_for_model(data["id"])
    data["active_job"] = active
    return data


def get_model_or_404(model_id: int):
    row = query_one("SELECT * FROM models WHERE id = ?", (model_id,))
    if row is None:
        return None
    return row


@models_bp.get("")
def list_models():
    rows = query("SELECT * FROM models ORDER BY created_at DESC, id DESC")
    return jsonify({"models": [serialize_model(row) for row in rows]})


@models_bp.post("")
def create_model():
    payload = request.get_json(silent=True) or {}
    name = str(payload.get("name", "")).strip()
    if not 1 <= len(name) <= 64:
        return jsonify({"error": "model name must be 1-64 characters"}), 400
    if query_one("SELECT id FROM models WHERE name = ? COLLATE NOCASE", (name,)):
        return jsonify({"error": "a model with this name already exists"}), 409

    if payload.get("consent_confirmed") is not True:
        return jsonify(
            {"error": "you must confirm ownership or explicit permission for the voice data"}
        ), 400

    sample_rate = str(payload.get("sample_rate", "48k"))
    if sample_rate not in SAMPLE_RATES:
        return jsonify({"error": "sample_rate must be one of %s" % (SAMPLE_RATES,)}), 400
    f0_method = str(payload.get("f0_method", "rmvpe"))
    if f0_method not in F0_METHODS:
        return jsonify({"error": "f0_method must be one of %s" % (F0_METHODS,)}), 400

    def bounded(key, default, low, high):
        try:
            value = int(payload.get(key, default))
        except (TypeError, ValueError):
            return None
        return max(low, min(high, value))

    epochs = bounded("epochs", 200, 5, 2000)
    batch_size = bounded("batch_size", 8, 1, 32)
    save_every = bounded("save_every_epochs", 50, 5, 500)
    if None in (epochs, batch_size, save_every):
        return jsonify({"error": "epochs, batch_size and save_every_epochs must be integers"}), 400

    description = str(payload.get("description", ""))[:1000]
    consent_note = str(payload.get("consent_note", ""))[:1000]

    model_id = execute(
        "INSERT INTO models (name, description, sample_rate, version, epochs, batch_size, "
        "f0_method, save_every_epochs, status, consent_confirmed, consent_note, created_at, "
        "updated_at) VALUES (?, ?, ?, 'v2', ?, ?, ?, ?, 'draft', 1, ?, ?, ?)",
        (name, description, sample_rate, epochs, batch_size, f0_method, save_every,
         consent_note, utcnow(), utcnow()),
    )
    return jsonify({"model": serialize_model(query_one("SELECT * FROM models WHERE id = ?", (model_id,)))}), 201


@models_bp.patch("/<int:model_id>")
def update_model(model_id: int):
    model = get_model_or_404(model_id)
    if model is None:
        return jsonify({"error": "model not found"}), 404
    if model["status"] in ("queued", "training"):
        return jsonify({"error": "cannot edit a model while training is active"}), 409
    payload = request.get_json(silent=True) or {}
    name = payload.get("name")
    description = payload.get("description")
    with transaction() as conn:
        if name is not None:
            name = str(name).strip()
            if not 1 <= len(name) <= 64:
                return jsonify({"error": "model name must be 1-64 characters"}), 400
            clash = conn.execute(
                "SELECT id FROM models WHERE name = ? COLLATE NOCASE AND id != ?",
                (name, model_id),
            ).fetchone()
            if clash:
                return jsonify({"error": "a model with this name already exists"}), 409
            conn.execute(
                "UPDATE models SET name = ?, updated_at = ? WHERE id = ?",
                (name, utcnow(), model_id),
            )
        if description is not None:
            conn.execute(
                "UPDATE models SET description = ?, updated_at = ? WHERE id = ?",
                (str(description)[:1000], utcnow(), model_id),
            )
    return jsonify({"model": serialize_model(query_one("SELECT * FROM models WHERE id = ?", (model_id,)))})


@models_bp.delete("/<int:model_id>")
def delete_model(model_id: int):
    model = get_model_or_404(model_id)
    if model is None:
        return jsonify({"error": "model not found"}), 404
    active = job_engine.active_job_for_model(model_id)
    if active:
        return jsonify({"error": "cancel the active training job before deleting this model"}), 409
    removed_files = []
    with transaction() as conn:
        upload_rows = conn.execute(
            "SELECT * FROM uploads WHERE model_id = ?", (model_id,)
        ).fetchall()
        for row in upload_rows:
            try:
                path = storage.stored_path(current_app, row["stored_name"])
                if path.exists():
                    path.unlink()
                    removed_files.append(row["stored_name"])
            except ValueError:
                continue
        conn.execute("DELETE FROM file_tokens WHERE job_id IN "
                     "(SELECT id FROM jobs WHERE model_id = ?)", (model_id,))
        conn.execute(
            "DELETE FROM uploads WHERE model_id = ? OR id IN "
            "(SELECT upload_id FROM jobs WHERE model_id = ?) OR id IN "
            "(SELECT output_upload_id FROM jobs WHERE model_id = ?)",
            (model_id, model_id, model_id),
        )
        conn.execute("DELETE FROM jobs WHERE model_id = ?", (model_id,))
        conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
    return jsonify({"ok": True, "removed_files": len(removed_files)})


@models_bp.post("/<int:model_id>/recordings")
def attach_recordings(model_id: int):
    """Attach existing library uploads to this model's training dataset."""
    model = get_model_or_404(model_id)
    if model is None:
        return jsonify({"error": "model not found"}), 404
    if model["status"] in ("queued", "training"):
        return jsonify({"error": "cannot change the dataset while training is active"}), 409
    payload = request.get_json(silent=True) or {}
    upload_ids = payload.get("upload_ids", [])
    if not isinstance(upload_ids, list) or not all(isinstance(i, int) for i in upload_ids):
        return jsonify({"error": "upload_ids must be a list of integers"}), 400
    attached = 0
    with transaction() as conn:
        for upload_id in upload_ids:
            row = conn.execute(
                "SELECT * FROM uploads WHERE id = ? AND kind IN ('dataset', 'convert_input') "
                "AND (model_id IS NULL OR model_id = ?)",
                (upload_id, model_id),
            ).fetchone()
            if row is None:
                continue
            conn.execute(
                "UPDATE uploads SET model_id = ? WHERE id = ?", (model_id, upload_id)
            )
            attached += 1
    return jsonify({"ok": True, "attached": attached})


@models_bp.delete("/<int:model_id>/recordings/<int:upload_id>")
def remove_recording(model_id: int, upload_id: int):
    model = get_model_or_404(model_id)
    if model is None:
        return jsonify({"error": "model not found"}), 404
    if model["status"] in ("queued", "training"):
        return jsonify({"error": "cannot change the dataset while training is active"}), 409
    row = query_one(
        "SELECT * FROM uploads WHERE id = ? AND model_id = ? AND kind = 'dataset'",
        (upload_id, model_id),
    )
    if row is None:
        return jsonify({"error": "recording not found for this model"}), 404
    try:
        path = storage.stored_path(current_app, row["stored_name"])
        if path.exists():
            path.unlink()
    except ValueError:
        pass
    execute("DELETE FROM uploads WHERE id = ?", (upload_id,))
    return jsonify({"ok": True})


@models_bp.get("/<int:model_id>/recordings")
def list_recordings(model_id: int):
    model = get_model_or_404(model_id)
    if model is None:
        return jsonify({"error": "model not found"}), 404
    rows = query(
        "SELECT * FROM uploads WHERE model_id = ? AND kind = 'dataset' ORDER BY id",
        (model_id,),
    )
    return jsonify(
        {
            "recordings": [
                {
                    "id": row["id"],
                    "original_name": row["original_name"],
                    "format": row["format"],
                    "size_bytes": row["size_bytes"],
                    "duration_seconds": row["duration_seconds"],
                    "created_at": row["created_at"],
                    "url": "/api/uploads/%s/file" % row["id"],
                }
                for row in rows
            ]
        }
    )


@models_bp.post("/<int:model_id>/train")
def start_training(model_id: int):
    model = get_model_or_404(model_id)
    if model is None:
        return jsonify({"error": "model not found"}), 404
    if not model["consent_confirmed"]:
        return jsonify({"error": "consent confirmation missing on this model"}), 400
    dataset = query_one(
        "SELECT COUNT(*) AS n, COALESCE(SUM(duration_seconds), 0) AS seconds "
        "FROM uploads WHERE model_id = ? AND kind = 'dataset'",
        (model_id,),
    )
    if dataset["n"] == 0:
        return jsonify({"error": "add at least one voice recording before training"}), 400

    active = job_engine.active_job_for_model(model_id)
    if active:
        return jsonify({"error": "this model already has an active job (#%s)" % active["id"]}), 409

    params = {
        "epochs": model["epochs"],
        "batch_size": model["batch_size"],
        "sample_rate": model["sample_rate"],
        "f0_method": model["f0_method"],
        "save_every_epochs": model["save_every_epochs"],
        "dataset_files": dataset["n"],
        "dataset_seconds": dataset["seconds"],
    }
    job = job_engine.create_job("train", model_id, None, params)
    with transaction() as conn:
        conn.execute(
            "UPDATE models SET status = 'queued', updated_at = ? WHERE id = ?",
            (utcnow(), model_id),
        )
    warning = None
    if dataset["seconds"] and dataset["seconds"] < 600:
        warning = (
            "Dataset is under 10 minutes (%.1f min). RVC recommends at least "
            "10 minutes of clean audio for good results." % (dataset["seconds"] / 60.0)
        )
    return jsonify({"job": job, "warning": warning}), 201


@models_bp.get("/<int:model_id>/jobs")
def model_jobs(model_id: int):
    model = get_model_or_404(model_id)
    if model is None:
        return jsonify({"error": "model not found"}), 404

    rows = query("SELECT * FROM jobs WHERE model_id = ? ORDER BY id DESC", (model_id,))
    return jsonify({"jobs": [serialize_job(row) for row in rows]})


def _artifact_response(model_id: int, kind: str):
    model = get_model_or_404(model_id)
    if model is None:
        return jsonify({"error": "model not found"}), 404
    row = query_one(
        "SELECT * FROM uploads WHERE model_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
        (model_id, kind),
    )
    if row is None:
        return jsonify({"error": "artifact not available (model not trained yet)"}), 404
    try:
        path = storage.stored_path(current_app, row["stored_name"])
    except ValueError:
        return jsonify({"error": "invalid storage path"}), 400
    if not path.exists():
        return jsonify({"error": "artifact file missing on disk"}), 404
    return send_file(
        str(path),
        as_attachment=request.args.get("download") == "1",
        download_name=row["original_name"] or path.name,
    )


@models_bp.get("/<int:model_id>/weights")
def download_weights(model_id: int):
    return _artifact_response(model_id, "model_weights")


@models_bp.get("/<int:model_id>/index")
def download_index(model_id: int):
    return _artifact_response(model_id, "model_index")



# ============================================================
# SECTION: UPLOAD API
# ============================================================

"""Audio upload endpoints: WAV / MP3 / FLAC in, Range-served playback out."""


uploads_bp = Blueprint("api_uploads", __name__, url_prefix="/api/uploads")

UPLOAD_KINDS = ("dataset", "convert_input")
MIME_TYPES = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac"}


def serialize_upload(row) -> dict:
    data = dict(row)
    data["url"] = "/api/uploads/%s/file" % data["id"]
    if data["model_id"]:
        model = query_one("SELECT name FROM models WHERE id = ?", (data["model_id"],))
        data["model_name"] = model["name"] if model else None
    return data


def _duration_from_form(payload) -> float:
    """Duration is measured client-side during upload (Web Audio decode)."""
    raw = payload.get("duration")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0 or value > 86400 * 4:
        return None
    return round(value, 2)


@uploads_bp.post("")
def upload():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "multipart field 'file' is required"}), 400

    kind = request.form.get("kind", "dataset")
    if kind not in UPLOAD_KINDS:
        return jsonify({"error": "kind must be dataset or convert_input"}), 400

    model_id = request.form.get("model_id")
    model_id = int(model_id) if model_id and model_id.isdigit() else None
    if model_id is not None:
        model = query_one("SELECT * FROM models WHERE id = ?", (model_id,))
        if model is None:
            return jsonify({"error": "model not found"}), 404
        if model["status"] in ("queued", "training"):
            return jsonify({"error": "cannot change the dataset while training is active"}), 409

    original = display_name(uploaded.filename)
    extension = file_extension(uploaded.filename or "")
    if not is_allowed_filename(uploaded.filename or ""):
        return jsonify({"error": "only WAV, MP3 and FLAC files are supported"}), 415

    head = uploaded.read(SNIFF_LENGTH)
    uploaded.seek(0)
    sniffed = sniff_format(head)
    if not sniffed:
        return jsonify({"error": "file content is not recognised audio (WAV/MP3/FLAC)"}), 415
    if sniffed != extension:
        return jsonify(
            {"error": "extension .%s does not match detected content (%s)" % (extension, sniffed)}
        ), 415

    duration = _duration_from_form(request.form)

    # Quota check before the bytes hit the disk.
    config = current_app.config["CONFIG"]
    quota = storage.quota_state(get_db(), config)
    max_size = current_app.config["CONFIG"]["max_upload_mb"] * 1024 * 1024
    content_length = request.content_length or 0
    if content_length:
        if content_length > max_size:
            return jsonify({"error": "file exceeds the %s MB upload limit" % config["max_upload_mb"]}), 413
        if quota["free_bytes"] < content_length:
            return jsonify({"error": "storage quota exceeded", "storage": quota}), 507

    stored_name = storage.new_stored_name(extension)
    path = storage.uploads_dir(current_app) / stored_name
    size = 0
    with open(path, "wb") as out:
        while True:
            chunk = uploaded.read(1024 * 1024)
            if not chunk:
                break
            if size + len(chunk) > max_size:
                out.close()
                path.unlink(missing_ok=True)
                return jsonify({"error": "file exceeds the %s MB upload limit" % config["max_upload_mb"]}), 413
            out.write(chunk)
            size += len(chunk)

    if quota["free_bytes"] < size:
        path.unlink(missing_ok=True)
        return jsonify({"error": "storage quota exceeded", "storage": quota}), 507

    upload_id = execute(
        "INSERT INTO uploads (kind, original_name, stored_name, format, size_bytes, "
        "duration_seconds, model_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (kind, original, stored_name, extension, size, duration, model_id, utcnow()),
    )
    row = query_one("SELECT * FROM uploads WHERE id = ?", (upload_id,))
    return jsonify({"upload": serialize_upload(row)}), 201


@uploads_bp.get("")
def list_uploads():
    kind = request.args.get("kind")
    model_id = request.args.get("model_id")
    where, args = ["kind IN ('dataset', 'convert_input')"], []
    if kind in UPLOAD_KINDS:
        where.append("kind = ?")
        args.append(kind)
    if model_id and model_id.isdigit():
        where.append("model_id = ?")
        args.append(int(model_id))
    rows = query(
        "SELECT * FROM uploads WHERE %s ORDER BY id DESC LIMIT 500" % " AND ".join(where),
        args,
    )
    return jsonify({"uploads": [serialize_upload(row) for row in rows]})


@uploads_bp.delete("/<int:upload_id>")
def delete_upload(upload_id: int):
    row = query_one("SELECT * FROM uploads WHERE id = ?", (upload_id,))
    if row is None:
        return jsonify({"error": "upload not found"}), 404
    if row["model_id"]:
        model = query_one("SELECT status FROM models WHERE id = ?", (row["model_id"],))
        if model and model["status"] in ("queued", "training"):
            return jsonify({"error": "file is part of a model that is training"}), 409
    job = query_one(
        "SELECT id, status FROM jobs WHERE upload_id = ? AND status IN ('queued', 'running')",
        (upload_id,),
    )
    if job:
        return jsonify({"error": "file is used by active job #%s" % job["id"]}), 409
    try:
        path = storage.stored_path(current_app, row["stored_name"])
        if path.exists():
            path.unlink()
    except ValueError:
        pass
    execute("DELETE FROM uploads WHERE id = ?", (upload_id,))
    return jsonify({"ok": True})


@uploads_bp.get("/<int:upload_id>/file")
def serve_upload(upload_id: int):
    row = query_one("SELECT * FROM uploads WHERE id = ?", (upload_id,))
    if row is None:
        return jsonify({"error": "upload not found"}), 404
    try:
        path = storage.stored_path(current_app, row["stored_name"])
    except ValueError:
        return jsonify({"error": "invalid storage path"}), 400
    if not path.exists():
        return jsonify({"error": "file missing on disk"}), 404
    response = send_from_directory(
        storage.uploads_dir(current_app),
        row["stored_name"],
        mimetype=MIME_TYPES.get(row["format"], "application/octet-stream"),
        conditional=True,  # enables Range requests -> audio seeking
        as_attachment=request.args.get("download") == "1",
        download_name=row["original_name"] or row["stored_name"],
    )
    response.headers["Accept-Ranges"] = "bytes"
    return response



# ============================================================
# SECTION: CONVERSION + JOBS API
# ============================================================

"""Audio conversion studio API: create conversion jobs, download results."""


convert_bp = Blueprint("api_convert", __name__, url_prefix="/api")

OUTPUT_FORMATS = ("wav", "flac", "mp3")
F0_METHODS = ("rmvpe", "pm")
# PyMSS catalog models that ship two stems (vocals + instrumental).
SEPARATION_MODELS = {
    "bs_roformer_ep_317_sdr_12.9755": "BS-Roformer (recommended, high quality)",
    "bs_roformer_ep_368_sdr_12.9628": "BS-Roformer v2 (alternative tuning)",
    "mdx23c": "MDX23C (faster, lighter)",
}


def _clamp(value, low, high, default):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return min(max(value, low), high)


@convert_bp.post("/convert")
def create_conversion():
    payload = request.get_json(silent=True) or {}

    if payload.get("consent_confirmed") is not True:
        return jsonify(
            {"error": "you must confirm you own or have permission to use this audio"}
        ), 400

    model_id = payload.get("model_id")
    model = (
        query_one("SELECT * FROM models WHERE id = ?", (int(model_id),))
        if isinstance(model_id, int) or str(model_id).isdigit()
        else None
    )
    if model is None:
        return jsonify({"error": "voice model not found"}), 404
    if model["status"] != "ready":
        return jsonify({"error": "model is not trained yet (status: %s)" % model["status"]}), 409

    upload_id = payload.get("upload_id")
    upload = (
        query_one(
            "SELECT * FROM uploads WHERE id = ? AND kind IN ('dataset', 'convert_input')",
            (int(upload_id),),
        )
        if isinstance(upload_id, int) or str(upload_id).isdigit()
        else None
    )
    if upload is None:
        return jsonify({"error": "input audio not found"}), 404

    # One active job per input file keeps outputs unambiguous.
    existing = query_one(
        "SELECT id FROM jobs WHERE upload_id = ? AND status IN ('queued', 'running')",
        (upload["id"],),
    )
    if existing:
        return jsonify({"error": "this file already has a job in progress (#%s)" % existing["id"]}), 409

    f0_method = str(payload.get("f0_method", "rmvpe"))
    if f0_method not in F0_METHODS:
        return jsonify({"error": "f0_method must be rmvpe or pm"}), 400
    output_format = str(payload.get("output_format", "wav"))
    if output_format not in OUTPUT_FORMATS:
        return jsonify({"error": "output_format must be one of %s" % (OUTPUT_FORMATS,)}), 400
    separation_model = str(payload.get("separation_model", "") or "")
    if separation_model and separation_model not in SEPARATION_MODELS:
        return jsonify({"error": "unknown separation model"}), 400

    params = {
        "pitch": int(_clamp(payload.get("pitch", 0), -24, 24, 0)),
        "f0_method": f0_method,
        "index_rate": round(_clamp(payload.get("index_rate", 0.75), 0.0, 1.0, 0.75), 3),
        "rms_mix_rate": round(_clamp(payload.get("rms_mix_rate", 0.25), 0.0, 1.0, 0.25), 3),
        "protect": round(_clamp(payload.get("protect", 0.33), 0.0, 0.5, 0.33), 3),
        "music_mode": bool(payload.get("music_mode", False)),
        "separation_model": separation_model or "bs_roformer_ep_317_sdr_12.9755",
        "output_format": output_format,
        "input_name": upload["original_name"],
    }
    job = job_engine.create_job("convert", model["id"], upload["id"], params)
    return jsonify({"job": job}), 201


@convert_bp.get("/jobs/<int:job_id>/output")
def download_output(job_id: int):
    job = query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if job is None or job["status"] != "succeeded" or not job["output_upload_id"]:
        return jsonify({"error": "no output available for this job"}), 404
    upload = query_one("SELECT * FROM uploads WHERE id = ?", (job["output_upload_id"],))
    if upload is None:
        return jsonify({"error": "output file record missing"}), 404
    try:
        path = storage.stored_path(current_app, upload["stored_name"])
    except ValueError:
        return jsonify({"error": "invalid storage path"}), 400
    if not path.exists():
        return jsonify({"error": "output file missing on disk"}), 404
    mimetype = {
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "flac": "audio/flac",
    }.get(upload["format"], "application/octet-stream")
    return send_file(
        str(path),
        mimetype=mimetype,
        conditional=True,
        as_attachment=request.args.get("download") == "1",
        download_name=upload["original_name"] or ("converted_%s.%s" % (job_id, upload["format"])),
    )


@convert_bp.get("/separation-models")
def separation_models():
    return jsonify({"models": SEPARATION_MODELS})


"""Public job endpoints: list, detail, cancel (drives history + progress UI)."""


jobs_bp = Blueprint("api_jobs", __name__, url_prefix="/api/jobs")


@jobs_bp.get("")
def list_jobs():
    job_engine.reap_stale_jobs(current_app)
    job_type = request.args.get("type")
    status = request.args.get("status")
    model_id = request.args.get("model_id")
    limit = min(int(request.args.get("limit", 100) or 100), 500)
    offset = max(int(request.args.get("offset", 0) or 0), 0)

    where, args = ["1 = 1"], []
    if job_type in ("train", "convert"):
        where.append("type = ?")
        args.append(job_type)
    if status in ("queued", "running", "succeeded", "failed", "canceled"):
        where.append("status = ?")
        args.append(status)
    if model_id and model_id.isdigit():
        where.append("model_id = ?")
        args.append(int(model_id))

    rows = query(
        "SELECT * FROM jobs WHERE %s ORDER BY id DESC LIMIT ? OFFSET ?" % " AND ".join(where),
        args + [limit, offset],
    )
    total = query_one("SELECT COUNT(*) AS n FROM jobs WHERE %s" % " AND ".join(where), args)["n"]
    return jsonify({"jobs": [serialize_job(row) for row in rows], "total": total})


@jobs_bp.get("/<int:job_id>")
def job_detail(job_id: int):
    job_engine.reap_stale_jobs(current_app)
    row = query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if row is None:
        return jsonify({"error": "job not found"}), 404
    return jsonify({"job": serialize_job(row)})


@jobs_bp.post("/<int:job_id>/cancel")
def cancel(job_id: int):
    result = job_engine.request_cancel(job_id)
    if "error" in result:
        return jsonify(result), 409
    return jsonify(result)



# ============================================================
# SECTION: INTERNAL WORKER API
# ============================================================

"""Internal endpoints for GPU workers (authenticated with X-Worker-Key).

Protocol (pull-based; the GPU machine needs no inbound ports):

1. ``POST /api/internal/heartbeat``  every ~20s with capabilities.
2. ``POST /api/internal/jobs/claim`` long-poll style; returns a job spec
   plus one-time download tokens, or 204 when the queue is empty.
3. ``GET  /api/internal/files/<token>`` download job input files.
4. ``POST /api/internal/jobs/<id>/progress`` while running; the response
   carries ``cancel_requested`` so the worker can stop early.
5. ``POST /api/internal/jobs/<id>/result`` multipart upload of artifacts
   (trained .pth + .index, or converted audio), or ``/fail`` on error.
"""


internal_bp = Blueprint("api_internal", __name__, url_prefix="/api/internal")


@internal_bp.post("/heartbeat")
@require_worker_key
def heartbeat():
    payload = request.get_json(silent=True) or {}
    worker_id = str(payload.get("worker_id", "")).strip()[:120]
    if not worker_id:
        return jsonify({"error": "worker_id required"}), 400
    capabilities = payload.get("capabilities", {}) or {}
    with transaction() as conn:
        conn.execute(
            "INSERT INTO workers (worker_id, last_seen, capabilities_json, current_job_id, active) "
            "VALUES (?, ?, ?, ?, 1) "
            "ON CONFLICT(worker_id) DO UPDATE SET last_seen = excluded.last_seen, "
            "capabilities_json = excluded.capabilities_json, "
            "current_job_id = excluded.current_job_id, active = 1",
            (
                worker_id,
                utcnow(),
                json.dumps(capabilities)[:4000],
                payload.get("current_job_id"),
            ),
        )
    return jsonify({"ok": True, "now": utcnow()})


@internal_bp.post("/jobs/claim")
@require_worker_key
def claim():
    payload = request.get_json(silent=True) or {}
    worker_id = str(payload.get("worker_id", "")).strip()[:120]
    if not worker_id:
        return jsonify({"error": "worker_id required"}), 400
    spec = job_engine.claim_next_job(current_app, worker_id)
    if spec is None:
        return Response(status=204)
    # Stamp the worker's active job for the dashboard.
    with transaction() as conn:
        conn.execute(
            "INSERT INTO workers (worker_id, last_seen, capabilities_json, current_job_id, active) "
            "VALUES (?, ?, '{}', ?, 1) "
            "ON CONFLICT(worker_id) DO UPDATE SET last_seen = excluded.last_seen, "
            "current_job_id = excluded.current_job_id, active = 1",
            (worker_id, utcnow(), spec["job"]["id"]),
        )
    spec["download_base"] = "/api/internal/files/"
    return jsonify(spec)


@internal_bp.post("/jobs/<int:job_id>/progress")
@require_worker_key
def progress(job_id: int):
    payload = request.get_json(silent=True) or {}
    job = query_one("SELECT id, status, worker_id FROM jobs WHERE id = ?", (job_id,))
    if job is None or job["status"] != "running":
        return jsonify({"error": "job not running"}), 409
    if payload.get("status") == "canceled":
        # Worker acknowledged a cancel; finalise the job.
        job_engine.acknowledge_canceled(current_app, job_id)
        return jsonify({"ok": True, "final": "canceled"})
    if payload.get("status") == "failed":
        job_engine.fail_job(current_app, job_id, payload.get("error", "worker reported failure"))
        return jsonify({"ok": True, "final": "failed"})
    result = job_engine.update_progress(current_app, job_id, payload)
    return jsonify(result)


@internal_bp.post("/jobs/<int:job_id>/fail")
@require_worker_key
def fail(job_id: int):
    payload = request.get_json(silent=True) or {}
    job_engine.fail_job(
        current_app, job_id, payload.get("error", "worker reported failure")
    )
    return jsonify({"ok": True})


RESULT_FIELDS = {
    "weights": ("model_weights", "pth"),
    "index": ("model_index", "index"),
    "output": ("output", "wav"),
}


@internal_bp.post("/jobs/<int:job_id>/result")
@require_worker_key
def result(job_id: int):
    job = query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if job is None:
        return jsonify({"error": "job not found"}), 404
    if job["status"] != "running":
        return jsonify({"error": "job not running"}), 409

    meta = {}
    if request.form.get("meta"):
        try:
            meta = json.loads(request.form["meta"])
        except ValueError:
            meta = {}

    max_bytes = current_app.config["ARTIFACT_MAX_MB"] * 1024 * 1024
    saved = []
    errors = []
    with transaction() as conn:
        for field, (kind, fallback_ext) in RESULT_FIELDS.items():
            uploaded = request.files.get(field)
            if uploaded is None or not uploaded.filename:
                continue
            head = uploaded.read(SNIFF_LENGTH)
            uploaded.seek(0)
            if kind == "model_weights":
                if not sniff_is_torch_checkpoint(head):
                    errors.append("%s: not a torch checkpoint" % field)
                    continue
                extension = "pth"
            else:
                extension = (uploaded.filename.rsplit(".", 1)[-1] or "").lower()
                extension = "".join(ch for ch in extension if ch.isalnum())[:8] or fallback_ext
                if kind == "model_index":
                    if extension != "index":
                        errors.append("%s: expected .index file" % field)
                        continue
                elif sniff_format(head) not in ("wav", "mp3", "flac"):
                    errors.append("%s: not recognised audio" % field)
                    continue

            original_name = uploaded.filename[:120]
            stored_name = storage.new_stored_name(extension)
            path = storage.uploads_dir(current_app) / stored_name
            size = 0
            with open(path, "wb") as out:
                while True:
                    chunk = uploaded.read(1024 * 1024)
                    if not chunk:
                        break
                    if size + len(chunk) > max_bytes:
                        size = -1
                        break
                    out.write(chunk)
                    size += len(chunk)
            if size < 0:
                path.unlink(missing_ok=True)
                errors.append("%s: exceeds artifact size limit" % field)
                continue

            duration = meta.get("output_duration") if kind == "output" else None
            upload_id = conn.execute(
                "INSERT INTO uploads (kind, original_name, stored_name, format, size_bytes, "
                "duration_seconds, model_id, job_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (kind, original_name, stored_name, extension, size, duration,
                 job["model_id"] if kind != "output" else None, job_id, utcnow()),
            ).lastrowid
            saved.append(
                {
                    "kind": kind,
                    "upload_id": upload_id,
                    "size_bytes": size,
                    "duration_seconds": duration,
                }
            )

    if job["type"] == "train" and not any(s["kind"] == "model_weights" for s in saved):
        errors.append("training jobs must return weights")
    if job["type"] == "convert" and not any(s["kind"] == "output" for s in saved):
        errors.append("conversion jobs must return output audio")
    if errors:
        for item in saved:  # roll back partial artifacts
            execute("DELETE FROM uploads WHERE id = ?", (item["upload_id"],))
        job_engine.fail_job(current_app, job_id, "; ".join(errors))
        return jsonify({"error": "; ".join(errors)}), 400

    job_engine.finish_job_success(current_app, job_id, meta, saved)
    return jsonify({"ok": True, "artifacts": saved})


@internal_bp.get("/files/<token>")
def download_by_token(token: str):
    """Worker file download. Auth: valid worker key OR unguessable token."""

    if not worker_authorized():
        return jsonify({"error": "invalid or missing worker key"}), 401
    row = query_one(
        "SELECT t.*, u.stored_name, u.original_name, u.format FROM file_tokens t "
        "JOIN uploads u ON u.id = t.upload_id WHERE t.token = ?",
        (token,),
    )
    if row is None:
        return jsonify({"error": "unknown token"}), 404
    try:
        path = storage.stored_path(current_app, row["stored_name"])
    except ValueError:
        return jsonify({"error": "invalid storage path"}), 400
    if not path.exists():
        return jsonify({"error": "file missing on disk"}), 404
    return send_file(str(path), as_attachment=True, download_name=row["original_name"] or path.name)



# ============================================================
# SECTION: WORKER SETTINGS
# ============================================================

"""Worker settings: CLI flags + environment variables.

Run example:
    python worker.py \\
        --control https://yourname.pythonanywhere.com \\
        --worker-key <the same secret as in the control config> \\
        --rvc-root /opt/RVC-WebUI
"""


def worker_build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RVC Studio GPU worker daemon")
    parser.add_argument("--control", default=os.environ.get("RVS_CONTROL_URL", "http://127.0.0.1:5000"),
                        help="Base URL of the RVC Studio control site")
    parser.add_argument("--worker-key", default=os.environ.get("RVS_WORKER_KEY", ""),
                        help="Shared secret configured on the control site")
    parser.add_argument("--rvc-root", default=os.environ.get("RVS_RVC_ROOT", "./RVC"),
                        help="Path to a clone of Retrieval-based-Voice-Conversion-WebUI")
    parser.add_argument("--workdir", default=os.environ.get("RVS_WORKDIR", "./jobs"),
                        help="Scratch directory for downloads and experiments")
    parser.add_argument("--worker-id", default=os.environ.get("RVS_WORKER_ID", ""),
                        help="Human-readable worker name (default: hostname)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                        help="Compute device used for RVC stages")
    parser.add_argument("--gpu", default="0", help="CUDA device index (e.g. 0)")
    parser.add_argument("--poll-interval", type=float, default=5.0,
                        help="Seconds between job claims when idle")
    parser.add_argument("--heartbeat-interval", type=float, default=20.0)
    parser.add_argument("--timeout", type=int, default=6 * 3600,
                        help="Maximum seconds a single job may run")
    return parser


def worker_load_settings(argv=None) -> dict:
    args = worker_build_parser().parse_args(argv)
    settings = vars(args)
    if not settings["worker_id"]:
        settings["worker_id"] = "worker-" + os.uname().nodename
    settings["control"] = settings["control"].rstrip("/")
    return settings



# ============================================================
# SECTION: CONTROL CLIENT
# ============================================================

"""HTTP client for the control backend (heartbeat, claim, progress, result)."""


class ControlError(Exception):
    pass


class ControlClient:
    def __init__(self, base_url: str, worker_key: str, worker_id: str, timeout: float = 30):
        self.base_url = base_url.rstrip("/")
        self.worker_key = worker_key
        self.worker_id = worker_id
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"X-Worker-Key": worker_key})

    def _url(self, path: str) -> str:
        return self.base_url + path

    def heartbeat(self, capabilities: dict, current_job_id=None) -> dict:
        response = self.session.post(
            self._url("/api/internal/heartbeat"),
            json={
                "worker_id": self.worker_id,
                "capabilities": capabilities,
                "current_job_id": current_job_id,
            },
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise ControlError("heartbeat failed: %s %s" % (response.status_code, response.text[:200]))
        return response.json()

    def claim(self) -> dict | None:
        """Return the next job spec, or None when the queue is empty."""
        response = self.session.post(
            self._url("/api/internal/jobs/claim"),
            json={"worker_id": self.worker_id},
            timeout=self.timeout,
        )
        if response.status_code == 204:
            return None
        if response.status_code == 401:
            raise ControlError("worker key rejected by control server")
        if response.status_code != 200:
            raise ControlError("claim failed: %s" % response.status_code)
        return response.json()

    def progress(self, job_id: int, payload: dict) -> dict:
        """Send a progress update; returns {'cancel_requested': bool}."""
        response = self.session.post(
            self._url("/api/internal/jobs/%s/progress" % job_id),
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code == 409:
            # Job was closed server-side (canceled/reaped); stop reporting.
            return {"cancel_requested": True, "gone": True}
        if response.status_code != 200:
            return {"cancel_requested": False}
        return response.json()

    def report_failure(self, job_id: int, error: str) -> None:
        self.progress(job_id, {"status": "failed", "error": str(error)[:3800]})

    def download_file(self, token: str, destination: str) -> str:
        response = self.session.get(
            self._url("/api/internal/files/%s" % token), stream=True, timeout=600
        )
        if response.status_code != 200:
            raise ControlError("download failed (%s): %s" % (response.status_code, token[:8]))
        with open(destination, "wb") as out:
            for chunk in response.iter_content(chunk_size=1024 * 256):
                out.write(chunk)
        return destination

    def upload_result(self, job_id: int, files: dict, meta: dict) -> dict:
        """files: {'weights': path, 'index': path, 'output': path} (any subset)."""
        payload = {}
        handles = {}
        for field, path in files.items():
            if path:
                handles[field] = open(path, "rb")
        try:
            payload["meta"] = (None, json.dumps(meta), "application/json")
            for field, handle in handles.items():
                payload[field] = (field, handle, "application/octet-stream")
            response = self.session.post(
                self._url("/api/internal/jobs/%s/result" % job_id),
                files=payload,
                timeout=1800,
            )
        finally:
            for handle in handles.values():
                handle.close()
        if response.status_code != 200:
            raise ControlError("result upload failed: %s %s" % (response.status_code, response.text[:300]))
        return response.json()

    def wait_until_reachable(self, log=print) -> None:
        while True:
            try:
                response = self.session.get(self._url("/api/health"), timeout=10)
                if response.status_code == 200:
                    return
            except requests.RequestException:
                pass
            log("control server not reachable at %s — retrying in 10s" % self.base_url)
            time.sleep(10)



# ============================================================
# SECTION: RVC ENVIRONMENT
# ============================================================

"""RVC environment discovery and capability detection.

The worker does NOT reimplement any model code — it drives an existing
clone of https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
through the exact subprocess commands its own WebUI uses.
"""


def rvc_layout(rvc_root: str) -> dict:
    """Validate the RVC clone and report which assets are present."""
    root = Path(rvc_root).expanduser().resolve()
    markers = [
        root / "webui.py",
        root / "train" / "train.py",
        root / "train" / "preprocess.py",
        root / "train" / "dataset" / "extract_f0.py",
        root / "train" / "dataset" / "extract_hubert_feature.py",
        root / "train" / "train_index.py",
        root / "infer" / "cli.py",
        root / "tools" / "pymss" / "cli.py",
    ]
    missing_code = [str(marker) for marker in markers if not marker.exists()]
    return {
        "root": str(root),
        "code_ready": not missing_code,
        "missing_code": missing_code,
        "hubert": (root / "assets" / "hubert_base" / "pytorch_model.bin").exists(),
        "rmvpe": (root / "assets" / "rmvpe" / "rmvpe.pt").exists(),
        "pretrained_v2": {
            sr: [
                (root / "assets" / "pretrained_v2" / ("f0G%s.pth" % sr)).exists(),
                (root / "assets" / "pretrained_v2" / ("f0D%s.pth" % sr)).exists(),
            ]
            for sr in ("40k", "48k")
        },
        "mute_v2": (root / "logs" / "mute" / "3_feature768" / "mute.npy").exists(),
        "pymss_weights": any(
            (root / "assets" / "pymss_weights").glob("*.yaml")
        ) if (root / "assets" / "pymss_weights").exists() else False,
    }


def detect_capabilities(settings: dict) -> dict:
    """Probe the RVC interpreter for torch/CUDA and build the heartbeat payload."""
    probe = (
        "import json,sys\n"
        "info={'python':sys.version.split()[0],'platform':sys.platform}\n"
        "try:\n"
        "    import torch\n"
        "    info['torch']=torch.__version__\n"
        "    info['cuda']=torch.cuda.is_available()\n"
        "    if info['cuda']:\n"
        "        info['device_name']=torch.cuda.get_device_name(0)\n"
        "        info['vram_gb']=round(torch.cuda.get_device_properties(0).total_memory/1e9,1)\n"
        "except Exception as e:\n"
        "    info['torch']=None; info['torch_error']=str(e)[:200]; info['cuda']=False\n"
        "try:\n"
        "    import soundfile\n"
        "    info['soundfile']=soundfile.__version__\n"
        "except Exception:\n"
        "    info['soundfile']=None\n"
        "print(json.dumps(info))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    info = {}
    try:
        info = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        info = {"torch": None, "cuda": False, "torch_error": result.stderr[-200:]}

    layout = rvc_layout(settings["rvc_root"])
    use_cuda = settings["device"] == "cuda" or (
        settings["device"] == "auto" and info.get("cuda")
    )

    return {
        "worker": settings["worker_id"],
        "python": info.get("python"),
        "torch": info.get("torch"),
        "torch_error": info.get("torch_error"),
        "gpu": bool(use_cuda),
        "device_name": info.get("device_name") if use_cuda else platform.processor() or "CPU",
        "vram_gb": info.get("vram_gb") if use_cuda else None,
        "rvc_ready": layout["code_ready"] and layout["hubert"] and layout["rmvpe"],
        "pretrained": {sr: all(ok) for sr, ok in layout["pretrained_v2"].items()},
        "mute_ready": layout["mute_v2"],
        "separation_ready": layout["pymss_weights"],
        "soundfile": info.get("soundfile"),
        "rvc_root": layout["root"],
    }


def training_ready(capabilities: dict, sample_rate: str) -> tuple:
    """(ok, problems) — can this worker run a full v2 training at sample_rate?"""
    problems = []
    if not capabilities.get("rvc_ready"):
        problems.append("RVC code/hubert/rmvpe assets missing (see docs/DEPLOYMENT_AI_SERVICE.md)")
    if not capabilities.get("pretrained", {}).get(sample_rate):
        problems.append("assets/pretrained_v2/f0%s.pth base models missing" % sample_rate)
    if not capabilities.get("mute_ready"):
        problems.append("logs/mute silence data missing (extract mute.zip)")
    return (not problems, problems)


def separation_ready(capabilities: dict) -> bool:
    return bool(capabilities.get("separation_ready"))



# ============================================================
# SECTION: STAGE RUNNER
# ============================================================

"""Run RVC pipeline stages as subprocesses, mirroring webui.py's behaviour.

Each stage:
* runs the same command the official WebUI runs, from the repo root;
* tails the stage's log file to parse real progress ("进度：x/y" batch lines,
  "轮次：N" epoch lines);
* reports progress through a callback and polls for cancellation;
* kills the whole process tree on cancel or timeout.
"""


PROGRESS_RE = re.compile(r"进度[：:]\s*(\d+)\s*/\s*(\d+)")
EPOCH_RE = re.compile(r"轮次[：:]\s*(\d+)")


class StageCancelled(Exception):
    pass


class StageFailed(Exception):
    pass


class StageRunner:
    def __init__(self, rvc_root: str, report, poll_seconds: float = 2.0):
        """report(progress_within_stage_0_1, detail_text) -> dict (cancel flag etc.)."""
        self.rvc_root = Path(rvc_root)
        self.report = report
        self.poll_seconds = poll_seconds
        self.cancelled = False
        self.last_detail = ""

    def request_cancel(self):
        self.cancelled = True

    def _check_cancel(self):
        if self.cancelled:
            raise StageCancelled()

    def run(self, command: list, log_path: Path, on_fraction=None, parse=None) -> str:
        """Run one stage. Returns the final log text.

        ``on_fraction(fraction, detail)`` receives parsed progress;
        ``parse(text, fraction)`` can remap raw log progress (e.g. epoch
        lines) into a (fraction, detail) pair before reporting.
        """
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        if "train/train.py" in " ".join(command):
            env["RVC_CUDA_GRAPH"] = "0"  # WebUI does the same for training

        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")

        print("[stage] %s" % " ".join(str(part) for part in command), flush=True)
        process = subprocess.Popen(
            [str(part) for part in command],
            cwd=str(self.rvc_root),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group → clean tree kill
        )
        try:
            return self._supervise(process, log_path, on_fraction, parse)
        finally:
            if process.poll() is None:
                self._kill_tree(process)

    def _supervise(self, process, log_path: Path, on_fraction, parse) -> str:
        while True:
            self._check_cancel()
            time.sleep(self.poll_seconds)
            text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            detail = self._tail(text)
            if on_fraction or parse:
                fraction = self._parse_fraction(text)
                if parse is not None:
                    fraction, detail = parse(text, fraction, detail)
                if on_fraction and fraction is not None:
                    on_fraction(fraction, detail)
            else:
                self.last_detail = detail
            if process.poll() is not None:
                if process.returncode != 0:
                    raise StageFailed(
                        "stage exited with code %s\n%s" % (process.returncode, self._tail(text))
                    )
                return text

    @staticmethod
    def _parse_fraction(text: str):
        matches = PROGRESS_RE.findall(text)
        if matches:
            current, total = int(matches[-1][0]), int(matches[-1][1])
            if total > 0:
                return min(current / total, 1.0)
        return None

    @staticmethod
    def _tail(text: str, lines: int = 3) -> str:
        stripped = [line for line in text.splitlines() if line.strip()]
        return " | ".join(stripped[-lines:])[-600:]

    @staticmethod
    def _kill_tree(process) -> None:
        try:
            group = os.getpgid(process.pid)
            os.killpg(group, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            try:
                process.terminate()
            except OSError:
                pass
        for _ in range(20):
            if process.poll() is not None:
                return
            time.sleep(0.1)
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except OSError:
            pass



# ============================================================
# SECTION: TRAINING PIPELINE
# ============================================================

"""RVC v2 training pipeline, driven exactly like the official WebUI does.

Stage sequence (commands run from the RVC repo root):

1. preprocess   python train/preprocess.py <dataset> <sr> <n_p> logs/<exp> False 3.7
2. f0 extract   python train/dataset/extract_f0.py {cpu|cuda variant} …
3. hubert feat  python train/dataset/extract_hubert_feature.py cuda:0 1 0 0 logs/<exp> v2 True
4. filelist + config (replicates webui.run_train_model's preparation)
5. train        python train/train.py -e <exp> -sr <sr> -f0 1 -bs N -g GPU
                -te EPOCHS -se SAVE_EVERY [-pg … -pd …] -l 1 -c 0 -sw 1 -v v2
6. index        python train/train_index.py <exp> v2 assets/indices <n_cpu> auto

Artifacts: assets/weights/<exp>.pth  +  assets/indices/<exp>_added_*.index
"""


SR_INT = {"32k": 32000, "40k": 40000, "48k": 48000}


def _parse_last_epoch(text: str, total_epochs: int):
    matches = EPOCH_RE.findall(text)
    if matches and total_epochs:
        return min(int(matches[-1]), total_epochs)
    return None


EPOCH_PARSER = _parse_last_epoch

# Progress windows per stage (fractions of the whole job).
WINDOWS = {
    "preprocess": (2, 8),
    "f0": (8, 22),
    "hubert": (22, 38),
    "train": (38, 88),
    "index": (88, 98),
}


def train_model(settings, capabilities, spec, dataset_files, workspace: Path, report) -> dict:
    """Run the full training; return {'weights': path, 'index': path, 'detail': str}.

    ``report(progress_percent, stage, detail)`` should return the control
    server's response (dict with 'cancel_requested').
    """
    train = spec["train"]
    rvc_root = Path(settings["rvc_root"])
    exp = train["exp_name"]
    sample_rate = train.get("sample_rate", "48k")
    sr_int = SR_INT[sample_rate]
    version = train.get("version", "v2")
    epochs = int(train.get("epochs", 200))
    batch_size = int(train.get("batch_size", 8))
    save_every = int(train.get("save_every_epochs", 50))
    f0_method = train.get("f0_method", "rmvpe")
    gpu = settings.get("gpu", "0")
    use_cuda = capabilities.get("gpu")

    dataset_dir = workspace / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for source in dataset_files:
        shutil.copy2(source, dataset_dir / Path(source).name)

    exp_dir = rvc_root / "logs" / exp
    exp_dir.mkdir(parents=True, exist_ok=True)

    state = {"progress": 1.0, "stage": "preprocess", "detail": ""}

    def make_reporter(stage):
        low, high = WINDOWS[stage]

        def reporter(progress_percent, stage_name, detail):
            response = report(min(progress_percent, high - 0.1), stage_name, detail)
            state.update(progress=progress_percent, stage=stage_name, detail=detail)
            return response

        return reporter

    runner = StageRunner(str(rvc_root), lambda fraction, detail: (state.update(fraction=fraction, detail=detail) or {}))

    # ---- stage 1: preprocess -------------------------------------------
    reporter = make_reporter("preprocess")

    def preprocess_progress(fraction, detail):
        percent = WINDOWS["preprocess"][0] + fraction * (WINDOWS["preprocess"][1] - WINDOWS["preprocess"][0])
        reporter(percent, "preprocess", detail)

    runner.run(
        [sys.executable, "train/preprocess.py", str(dataset_dir), str(sr_int), "4",
         "logs/%s" % exp, "False", "3.7"],
        exp_dir / "preprocess.log", preprocess_progress,
    )

    # ---- stage 2: f0 extraction ----------------------------------------
    reporter = make_reporter("f0")

    def f0_progress(fraction, detail):
        percent = WINDOWS["f0"][0] + fraction * (WINDOWS["f0"][1] - WINDOWS["f0"][0])
        reporter(percent, "f0-extract", detail)

    if use_cuda and f0_method == "rmvpe":
        f0_command = [sys.executable, "train/dataset/extract_f0.py", "cuda", "1", "0", str(gpu),
                      "logs/%s" % exp, "True"]
    else:
        f0_command = [sys.executable, "train/dataset/extract_f0.py", "cpu",
                      "logs/%s" % exp, "4", f0_method]
    runner.run(f0_command, exp_dir / "extract_f0_feature.log", f0_progress)

    # ---- stage 3: hubert features --------------------------------------
    reporter = make_reporter("hubert")

    def hubert_progress(fraction, detail):
        percent = WINDOWS["hubert"][0] + fraction * (WINDOWS["hubert"][1] - WINDOWS["hubert"][0])
        reporter(percent, "hubert-features", detail)

    if use_cuda:
        hubert_command = [sys.executable, "train/dataset/extract_hubert_feature.py",
                          "cuda:%s" % gpu, "1", "0", str(gpu), "logs/%s" % exp, version, "True"]
    else:
        hubert_command = [sys.executable, "train/dataset/extract_hubert_feature.py",
                          "cpu", "1", "0", "logs/%s" % exp, version, "False"]
    runner.run(hubert_command, exp_dir / "extract_f0_feature.log", hubert_progress)

    # ---- stage 4: filelist + config (as webui.run_train_model does) ----
    make_reporter("prepare")(WINDOWS["hubert"][1] + 1, "preparing", "writing filelist and config")
    _write_filelist(rvc_root, exp_dir, exp, sr_int, version)
    _write_config(rvc_root, exp_dir, sample_rate, version)

    # ---- stage 5: training ----------------------------------------------
    reporter = make_reporter("train")
    train_command = [
        sys.executable, "train/train.py",
        "-e", exp,
        "-sr", sample_rate,
        "-f0", "1",
        "-bs", str(batch_size),
        "-te", str(epochs),
        "-se", str(save_every),
        "-l", "1",
        "-c", "0",
        "-sw", "1",
        "-v", version,
    ]
    if use_cuda:
        train_command += ["-g", str(gpu)]
    pretrained_g = rvc_root / "assets" / "pretrained_v2" / ("f0G%s.pth" % sample_rate)
    pretrained_d = rvc_root / "assets" / "pretrained_v2" / ("f0D%s.pth" % sample_rate)
    if pretrained_g.exists() and pretrained_d.exists():
        train_command += ["-pg", str(pretrained_g), "-pd", str(pretrained_d)]
    else:
        print("[train] WARNING: pretrained base models missing — training from scratch", flush=True)

    train_log = exp_dir / "train.log"
    low, high = WINDOWS["train"]
    reporter = make_reporter("train")

    def parse_epochs(text, fraction, detail):
        epoch = EPOCH_PARSER(text, epochs)
        if epoch is not None:
            return (min(epoch / epochs, 1.0), "epoch %s/%s | %s" % (epoch, epochs, detail))
        if fraction is None:
            return (None, detail)
        return (fraction, detail)

    def train_progress(fraction, detail):
        reporter(low + fraction * (high - low), "training", detail)

    runner.run(train_command, train_log, train_progress, parse=parse_epochs)

    # ---- stage 6: index --------------------------------------------------
    reporter = make_reporter("index")

    def index_progress(fraction, detail):
        percent = WINDOWS["index"][0] + fraction * (WINDOWS["index"][1] - WINDOWS["index"][0])
        reporter(percent, "index", detail)

    import os

    n_cpu = str(max(1, (os.cpu_count() or 4) // 2))
    runner.run(
        [sys.executable, "train/train_index.py", exp, version,
         "assets/indices", n_cpu, "auto"],
        exp_dir / "train_index.log", index_progress,
    )

    # ---- collect artifacts ------------------------------------------------
    weights = rvc_root / "assets" / "weights" / ("%s.pth" % exp)
    if not weights.exists():
        raise StageFailed("training finished but weights were not written: %s" % weights)
    index = _find_index(rvc_root, exp)
    return {
        "weights": str(weights),
        "index": str(index) if index else None,
        "detail": "training complete (%s epochs, %s files)" % (epochs, len(dataset_files)),
    }


def _write_filelist(rvc_root: Path, exp_dir: Path, exp: str, sr_int: int, version: str) -> None:
    """Replicates webui.run_train_model's filelist generation (single speaker)."""
    gt_dir = exp_dir / "0_gt_wavs"
    feature_dir = exp_dir / ("3_feature256" if version == "v1" else "3_feature768")
    f0_dir = exp_dir / "2a_f0"
    f0nsf_dir = exp_dir / "2b-f0nsf"

    names = (
        {p.name.split(".")[0] for p in gt_dir.glob("*.wav")}
        & {p.name.split(".")[0] for p in feature_dir.glob("*.npy")}
        & {p.name.split(".")[0] for p in f0_dir.glob("*.wav.npy")}
        & {p.name.split(".")[0] for p in f0nsf_dir.glob("*.wav.npy")}
    )
    if not names:
        raise StageFailed("no usable audio survived preprocessing + feature extraction")

    lines = []
    for name in sorted(names):
        lines.append(
            "%s/%s.wav|%s/%s.npy|%s/%s.wav.npy|%s/%s.wav.npy|0"
            % (gt_dir.as_posix(), name, feature_dir.as_posix(), name,
               f0_dir.as_posix(), name, f0nsf_dir.as_posix(), name)
        )
    feature_dim = "256" if version == "v1" else "768"
    mute_line = (
        "{root}/logs/mute/0_gt_wavs/mute{sr}.wav|{root}/logs/mute/3_feature{dim}/mute.npy|"
        "{root}/logs/mute/2a_f0/mute.wav.npy|{root}/logs/mute/2b-f0nsf/mute.wav.npy|0"
    ).format(root=rvc_root.as_posix(), sr=sr_int, dim=feature_dim)
    lines.extend([mute_line, mute_line])
    random.shuffle(lines)
    (exp_dir / "filelist.txt").write_text("\n".join(lines), encoding="utf-8")


def _write_config(rvc_root: Path, exp_dir: Path, sample_rate: str, version: str) -> None:
    import json

    source = rvc_root / "configs" / version / ("%s.json" % sample_rate)
    if not source.exists():
        source = rvc_root / "configs" / version / ("%s.json" % sample_rate)
    if not source.exists():
        # Fall back to any matching sample-rate config (v1 layout keeps 40k.json).
        candidates = list((rvc_root / "configs" / version).glob("*%s.json" % sample_rate))
        if not candidates:
            raise StageFailed("missing training config: configs/%s/%s.json" % (version, sample_rate))
        source = candidates[0]
    config = json.loads(source.read_text(encoding="utf-8"))
    config.pop("speaker_info", None)
    (exp_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=4, sort_keys=True) + "\n", encoding="utf-8"
    )


def _find_index(rvc_root: Path, exp: str):
    """The index is linked into assets/indices as <exp>_added_*.index."""
    for root in (rvc_root / "assets" / "indices", rvc_root / "logs" / exp):
        if not root.exists():
            continue
        candidates = [
            path for path in root.glob("*.index")
            if exp in path.stem and "added" in path.stem
        ]
        if candidates:
            return max(candidates, key=lambda path: path.stat().st_mtime)
    return None



# ============================================================
# SECTION: INFERENCE + SEPARATION
# ============================================================

"""Voice conversion via RVC's infer/cli.py, plus the music-mode workflow.

Plain mode:
    python infer/cli.py --model M.pth --input IN --output OUT --pitch …
        --f0-method rmvpe --index I.index --index-rate … --rms-mix-rate …
        --protect … --format wav

Music mode (properly licensed separation, per the RVC 2.3 release notes the
separation backend is PyMSS/MSST):
    1. python -m tools.pymss.cli infer <model> -i IN -o sep/ --device cuda
    2. convert the Vocals stem with infer/cli.py
    3. remix converted vocals + original Instrumental stem (soundfile + numpy)
"""


def convert_audio(settings, capabilities, spec, files, workspace: Path, report) -> dict:
    """Run a conversion job. Returns {'output': path, 'duration': float}.

    files: {'model_weights': path|None, 'model_index': path|None, 'input': path}
    report(progress, stage, detail) -> control response dict.
    """
    convert = spec["convert"]
    rvc_root = Path(settings["rvc_root"])
    use_cuda = capabilities.get("gpu")
    device = "cuda" if use_cuda else "cpu"

    model_weights = files.get("model_weights")
    if not model_weights:
        raise StageFailed("no trained weights supplied for conversion")
    input_audio = files.get("input")
    if not input_audio:
        raise StageFailed("no input audio supplied for conversion")

    music_mode = bool(convert.get("music_mode"))
    output_format = convert.get("output_format", "wav")

    def run(command, timeout=3600):
        print("[infer] %s" % " ".join(str(part) for part in command), flush=True)
        result = subprocess.run(
            [str(part) for part in command],
            cwd=str(rvc_root),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode != 0:
            raise StageFailed(
                "command failed (%s): %s"
                % (result.returncode, (result.stderr or result.stdout)[-1200:])
            )
        return result

    if not music_mode:
        report(10, "converting", "voice conversion running")
        output_file = workspace / ("converted.%s" % output_format)
        run(_conversion_command(convert, model_weights, files.get("model_index"),
                                input_audio, output_file))
        report(85, "finalizing", "encoding output")
        return {"output": str(output_file), "duration": _duration(str(output_file))}

    # ---- music mode: separate, convert vocals, remix ----------------------
    report(8, "separating", "PyMSS vocal/instrumental separation running")
    separation_model = convert.get("separation_model") or "bs_roformer_ep_317_sdr_12.9755"
    sep_dir = workspace / "separated"
    sep_dir.mkdir(parents=True, exist_ok=True)
    run([
        sys.executable, "-m", "tools.pymss.cli", "infer", separation_model,
        "-i", str(input_audio), "-o", str(sep_dir), "--device", device, "--format", "wav",
        "--model-dir", str(rvc_root / "assets" / "pymss_weights"),
    ])
    vocals = _find_stem(sep_dir, ("vocals", "vocal"))
    instrumental = _find_stem(sep_dir, ("instrumental", "accompaniment", "other", "no_vocals"))
    if not vocals:
        raise StageFailed("separation produced no vocals stem in %s" % sep_dir)
    if not instrumental:
        raise StageFailed("separation produced no instrumental stem in %s" % sep_dir)

    report(45, "converting", "converting the isolated vocal stem")
    converted_vocals = workspace / "converted_vocals.wav"
    run(_conversion_command(convert, model_weights, files.get("model_index"),
                            vocals, converted_vocals, output_format="wav"))

    report(80, "remixing", "mixing converted vocals with the original instrumental")
    mixed = workspace / ("converted.%s" % output_format)
    if output_format == "wav":
        _remix(str(converted_vocals), str(instrumental), str(mixed))
    else:
        intermediate = workspace / "converted_mix.wav"
        _remix(str(converted_vocals), str(instrumental), str(intermediate))
        run(_conversion_command(convert, model_weights, files.get("model_index"),
                                intermediate, mixed, output_format=output_format, pitch=0))
    return {"output": str(mixed), "duration": _duration(str(mixed))}


def _conversion_command(convert, model_path, index_path, input_path, output_path,
                        output_format=None, pitch=None):
    command = [
        sys.executable, "infer/cli.py",
        "--model", str(Path(model_path)),
        "--input", str(Path(input_path)),
        "--output", str(Path(output_path)),
        "--pitch", str(convert.get("pitch", 0) if pitch is None else pitch),
        "--f0-method", convert.get("f0_method", "rmvpe"),
        "--index-rate", str(convert.get("index_rate", 0.75)),
        "--rms-mix-rate", str(convert.get("rms_mix_rate", 0.25)),
        "--protect", str(convert.get("protect", 0.33)),
    ]
    if index_path and float(convert.get("index_rate", 0.75)) > 0:
        command += ["--index", str(Path(index_path))]
    else:
        command += ["--index-rate", "0"]
    if output_format:
        command += ["--format", output_format]
    return command


def _find_stem(directory: Path, keywords):
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in (".wav", ".flac", ".mp3") and any(
            keyword in path.stem.lower() for keyword in keywords
        ):
            return path
    return None


def _remix(vocals_path: str, instrumental_path: str, output_path: str) -> None:
    """Sum converted vocals and the untouched instrumental at unity gain."""
    import numpy as np
    import soundfile as sf

    vocal_data, rate = sf.read(vocals_path, always_2d=True)
    back_data, back_rate = sf.read(instrumental_path, always_2d=True)
    if back_rate != rate:
        # Resample via librosa when rates differ (rare; PyMSS keeps input rate).
        import librosa

        back_data = librosa.load(instrumental_path, sr=rate, mono=False)[0].T
    channels = max(vocal_data.shape[1], back_data.shape[1])
    vocal_data = _fit_channels(vocal_data, channels)
    back_data = _fit_channels(back_data, channels)
    length = max(vocal_data.shape[0], back_data.shape[0])
    vocal_data = _fit_length(vocal_data, length)
    back_data = _fit_length(back_data, length)
    peak = float(np.max(np.abs(vocal_data + back_data))) or 1.0
    if peak > 0.99:  # normalise only to avoid clipping
        gain = 0.99 / peak
        vocal_data *= gain
        back_data *= gain
    sf.write(output_path, vocal_data + back_data, rate)


def _fit_channels(data, channels):
    if data.shape[1] == channels:
        return data
    if data.shape[1] == 1:
        return data.repeat(channels, axis=1)
    return data[:, :channels]


def _fit_length(data, length):
    if data.shape[0] == length:
        return data
    if data.shape[0] > length:
        return data[:length]
    padding = np.zeros((length - data.shape[0], data.shape[1]), dtype=data.dtype)
    return np.concatenate([data, padding], axis=0)


def _duration(path: str):
    try:
        import soundfile as sf

        return round(sf.info(path).duration, 2)
    except Exception:
        return None



# ============================================================
# SECTION: WORKER DAEMON
# ============================================================

"""RVC Studio GPU worker daemon.

Pulls jobs from the control site (PythonAnywhere) over HTTPS, runs them
against a local clone of the RVC WebUI repository, and reports progress +
artifacts back. The GPU machine needs no inbound ports.

    python worker.py --control https://USER.pythonanywhere.com \\
                     --worker-key SECRET --rvc-root /opt/RVC-WebUI

Run `python worker.py --check` to validate the environment without claiming jobs.
"""


class Worker:
    def __init__(self, settings: dict):
        self.settings = settings
        self.capabilities = {}
        self.current_job_id = None
        self.stop_requested = False
        self.client = ControlClient(
            settings["control"], settings["worker_key"], settings["worker_id"]
        )
        Path(settings["workdir"]).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ utils

    def log(self, message: str) -> None:
        print("[worker %s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)

    def request_stop(self, *_args):
        self.stop_requested = True
        self.log("stop requested — finishing current stage, then exiting")

    # ------------------------------------------------------------- capability

    def refresh_capabilities(self) -> dict:
        self.capabilities = environment.detect_capabilities(self.settings)
        return self.capabilities

    # ------------------------------------------------------------------- main

    def run_forever(self) -> None:
        self.log("starting worker — control=%s rvc-root=%s"
                 % (self.settings["control"], self.settings["rvc_root"]))
        self.client.wait_until_reachable(self.log)
        self.refresh_capabilities()
        self.log("capabilities: %s" % self.capabilities)

        signal.signal(signal.SIGINT, self.request_stop)
        signal.signal(signal.SIGTERM, self.request_stop)

        last_heartbeat = 0.0
        while not self.stop_requested:
            now = time.time()
            if now - last_heartbeat >= self.settings["heartbeat_interval"]:
                self.client.heartbeat(self.capabilities, self.current_job_id)
                last_heartbeat = now
            spec = self.safe_claim()
            if spec is None:
                time.sleep(self.settings["poll_interval"])
                continue
            try:
                self.execute(spec)
            except Exception as error:  # already reported inside; log anyway
                self.log("job #%s crashed: %s" % (spec["job"]["id"], error))
            finally:
                self.current_job_id = None
        self.log("worker stopped")

    def safe_claim(self):
        try:
            return self.client.claim()
        except ControlError as error:
            self.log("claim error: %s" % error)
            time.sleep(10)
            return None

    # ------------------------------------------------------------- execution

    def execute(self, spec: dict) -> None:
        job = spec["job"]
        job_id = job["id"]
        self.current_job_id = job_id
        self.log("claimed job #%s (%s)" % (job_id, job["type"]))
        workspace = Path(self.settings["workdir"]) / ("job_%s" % job_id)
        workspace.mkdir(parents=True, exist_ok=True)

        def report(progress: float, stage: str, detail: str = "") -> dict:
            response = self.client.progress(
                job_id, {"progress": float(progress), "stage": stage, "detail": str(detail)[:1500]}
            )
            if response.get("cancel_requested"):
                raise StageCancelled("cancel requested by user")
            return response

        started = time.time()

        def report(progress: float, stage: str, detail: str = "") -> dict:
            if time.time() - started > self.settings["timeout"]:
                raise StageFailed("job exceeded worker timeout (%ss)" % self.settings["timeout"])
            response = self.client.progress(
                job_id, {"progress": float(progress), "stage": stage, "detail": str(detail)[:1500]}
            )
            if response.get("cancel_requested"):
                raise StageCancelled("cancel requested by user")
            return response

        try:
            if job["type"] == "train":
                result = self._run_training(spec, workspace, report)
                self.client.upload_result(
                    job_id,
                    {"weights": result["weights"], "index": result["index"]},
                    {"detail": result["detail"]},
                )
                self.log("job #%s finished (train)" % job_id)
            else:
                result = self._run_conversion(spec, workspace, report)
                self.client.upload_result(
                    job_id,
                    {"output": result["output"]},
                    {"output_duration": result.get("duration"), "detail": "conversion complete"},
                )
                self.log("job #%s finished (convert)" % job_id)
        except StageCancelled:
            self.client.progress(job_id, {"status": "canceled"})
            self.log("job #%s canceled" % job_id)
        except Exception as error:
            self.log("job #%s failed: %s" % (job_id, error))
            self.client.report_failure(job_id, str(error))
        finally:
            self._cleanup(workspace)

    def _run_training(self, spec: dict, workspace: Path, report) -> dict:
        train = spec["train"]
        sample_rate = train.get("sample_rate", "48k")
        ready, problems = environment.training_ready(self.capabilities, sample_rate)
        if not ready:
            raise StageFailed("worker environment incomplete: " + "; ".join(problems))

        files = spec.get("files", {}).get("dataset", [])
        if not files:
            raise StageFailed("job spec contained no dataset files")
        report(1, "downloading", "fetching %s dataset files" % len(files))
        dataset_dir = workspace / "dataset"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        local_paths = []
        for index, entry in enumerate(files):
            destination = dataset_dir / ("input_%03d_%s" % (index, entry["filename"]))
            self.client.download_file(entry["token"], str(destination))
            local_paths.append(destination)
            report(1 + index * 0.5 / max(len(files), 1), "downloading", entry["filename"])

        return training_runner.train_model(
            self.settings, self.capabilities, spec, local_paths, workspace, report
        )

    def _run_conversion(self, spec: dict, workspace: Path, report) -> dict:
        convert = spec.get("convert", {})
        if not self.capabilities.get("rvc_ready"):
            raise StageFailed("worker environment incomplete: RVC assets missing")
        if convert.get("music_mode") and not environment.separation_ready(self.capabilities):
            raise StageFailed(
                "music mode requested but PyMSS weights are missing "
                "(download pymss_weights into assets/)"
            )

        files_spec = spec.get("files", {})
        report(2, "downloading", "fetching model and input audio")
        local = {}
        for field in ("model_weights", "model_index", "input_audio"):
            entry = files_spec.get(field)
            if not entry:
                continue
            suffix = Path(entry["filename"]).suffix or ".bin"
            destination = workspace / (field + suffix)
            self.client.download_file(entry["token"], str(destination))
            local[field] = str(destination)
        if "model_weights" not in local:
            raise StageFailed("job spec contained no model weights")
        if "input_audio" not in local:
            raise StageFailed("job spec contained no input audio")

        return inference_runner.convert_audio(
            self.settings, self.capabilities, spec, local, workspace, report
        )

    def _cleanup(self, workspace: Path) -> None:
        try:
            if workspace.exists():
                shutil.rmtree(workspace, ignore_errors=True)
        except OSError:
            pass


def check_only(settings: dict) -> int:
    capabilities = environment.detect_capabilities(settings)
    print("RVC root:      %s" % settings["rvc_root"])
    print("python:        %s" % capabilities["python"])
    print("torch:         %s" % capabilities["torch"])
    if capabilities.get("torch_error"):
        print("torch error:   %s" % capabilities["torch_error"])
    print("compute:       %s (%s)" % (
        "GPU" if capabilities["gpu"] else "CPU", capabilities["device_name"]))
    print("rvc ready:     %s" % capabilities["rvc_ready"])
    print("pretrained:    %s" % capabilities["pretrained"])
    print("mute data:     %s" % capabilities["mute_ready"])
    print("separation:    %s" % capabilities["separation_ready"])
    if not capabilities["rvc_ready"]:
        print("\nMissing pieces — see docs/DEPLOYMENT_AI_SERVICE.md")
        return 1
    return 0


def run_worker_cli(argv=None) -> int:
    settings = worker_load_settings(argv)
    if requests is None:
        print("error: worker mode needs the 'requests' package (pip install requests)")
        return 2
    if not settings["worker_key"]:
        print("error: --worker-key is required (or set RVS_WORKER_KEY)")
        return 2
    worker = Worker(settings)
    worker.run_forever()
    return 0



# ============================================================
# FLASK APP FACTORY
# ============================================================


def create_app(config_overrides: dict = None) -> Flask:
    """Control-site application: API + static frontend."""
    app = Flask(
        __name__,
        static_folder=str(APP_ROOT / "frontend"),
        static_url_path="/assets",
    )
    config = load_config()
    app.config["CONFIG"] = config
    app.config["DATA_DIR"] = config["data_dir"]
    app.config["MAX_CONTENT_LENGTH"] = config["max_upload_mb"] * 1024 * 1024
    app.config["STALE_JOB_SEC"] = config["job_stale_after_sec"]
    app.config["WORKER_OFFLINE_SEC"] = config["worker_offline_after_sec"]
    app.config["TOKEN_TTL_SEC"] = config["token_ttl_sec"]
    app.config["ARTIFACT_MAX_MB"] = config["artifact_max_mb"]
    if config_overrides:
        app.config.update(config_overrides)

    init_db(app)
    storage.ensure_layout(app)

    for blueprint in (
        pages_bp, auth_bp, dashboard_bp, models_bp,
        uploads_bp, convert_bp, jobs_bp, internal_bp,
    ):
        app.register_blueprint(blueprint)

    app.teardown_appcontext(close_db)
    app.before_request(guard_site_access)

    @app.errorhandler(404)
    def not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "not found"}), 404
        return "Not found", 404

    @app.errorhandler(413)
    def too_large(_error):
        limit_mb = app.config["CONFIG"]["max_upload_mb"]
        return (
            jsonify({"error": "file too large (limit %s MB per upload)" % limit_mb}),
            413,
        )

    return app




# ============================================================
# NAMESPACE SHIMS
# Sections above were merged from separate modules; these aliases keep
# the cross-module call sites (storage.x, job_engine.x, environment.x,
# training_runner.x, inference_runner.x) working unchanged.
# ============================================================

storage = types.SimpleNamespace(
    ensure_layout=ensure_layout,
    uploads_dir=uploads_dir,
    tmp_dir=tmp_dir,
    new_stored_name=new_stored_name,
    stored_path=stored_path,
    quota_state=quota_state,
)

job_engine = types.SimpleNamespace(
    create_job=create_job,
    active_job_for_model=active_job_for_model,
    claim_next_job=claim_next_job,
    update_progress=update_progress,
    clear_tokens=clear_tokens,
    finish_job_success=finish_job_success,
    fail_job=fail_job,
    request_cancel=request_cancel,
    acknowledge_canceled=acknowledge_canceled,
    reap_stale_jobs=reap_stale_jobs,
)

environment = types.SimpleNamespace(
    detect_capabilities=detect_capabilities,
    rvc_layout=rvc_layout,
    training_ready=training_ready,
    separation_ready=separation_ready,
)

training_runner = types.SimpleNamespace(train_model=train_model)
inference_runner = types.SimpleNamespace(convert_audio=convert_audio)




# ============================================================
# COMMAND LINE: serve / setup / selftest / check / worker
# ============================================================

WSGI_TEMPLATE = """import sys

path = "__ROOT__"
if path not in sys.path:
    sys.path.insert(0, path)

from app import create_app
application = create_app()
"""


def serve() -> int:
    """Development server (PythonAnywhere uses WSGI instead — see setup)."""
    port = int(os.environ.get("RVS_PORT", "5000"))
    debug = os.environ.get("RVS_DEBUG", "1") not in ("0", "false", "False")
    app = create_app()
    app.run(host="127.0.0.1", port=port, debug=debug, threaded=True)
    return 0


def selftest_in_process(app) -> bool:
    app.config["TESTING"] = True
    client = app.test_client()
    headers = {}
    site_key = app.config["CONFIG"].get("site_access_key")
    if site_key:
        headers["X-Site-Key"] = site_key
    checks = [
        ("GET /api/health", client.get("/api/health", headers=headers)),
        ("GET /api/stats", client.get("/api/stats", headers=headers)),
        ("GET /api/models", client.get("/api/models", headers=headers)),
        ("GET /api/uploads", client.get("/api/uploads", headers=headers)),
        ("GET /api/jobs", client.get("/api/jobs", headers=headers)),
        ("GET /api/worker-status", client.get("/api/worker-status", headers=headers)),
        ("GET / (single-page UI)", client.get("/", headers=headers)),
        ("GET /studio (page route)", client.get("/studio", headers=headers)),
        ("GET /login (page route)", client.get("/login", headers=headers)),
    ]
    all_ok = True
    for name, response in checks:
        ok = response.status_code == 200
        all_ok = all_ok and ok
        print("  %s %s -> %s" % ("PASS" if ok else "FAIL", name, response.status_code))
    index = client.get("/", headers=headers)
    single_file_ok = (
        b'id="shell"' in index.data and b"login-view" in index.data
    )
    print("  %s one HTML file serves the SPA (#shell + #login-view present)"
          % ("PASS" if single_file_ok else "FAIL"))
    return all_ok and single_file_ok


def cmd_setup(argv) -> int:
    """Create instance/config.json, verify the app, print WSGI snippet."""
    parser = argparse.ArgumentParser(prog="app.py setup")
    parser.add_argument("--site-key", default="",
                        help="passcode for the web UI (recommended on PythonAnywhere)")
    parser.add_argument("--worker-key", default="",
                        help="shared secret for GPU workers (random by default)")
    parser.add_argument("--quota-mb", type=int, default=2048)
    parser.add_argument("--force", action="store_true",
                        help="rewrite the config even if it exists")
    args = parser.parse_args(argv)

    config = load_config()  # creates the file with a random worker key
    config_path = Path(config["config_path"])
    changed = False
    if args.worker_key:
        config["worker_key"] = args.worker_key
        changed = True
    if args.site_key:
        config["site_access_key"] = args.site_key
        changed = True
    if args.quota_mb != 2048:
        config["storage_quota_mb"] = args.quota_mb
        changed = True
    if args.force or changed:
        persistable = {key: value for key, value in config.items() if key != "config_path"}
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(persistable, indent=2, sort_keys=True) + "\n")
        print("wrote %s" % config_path)

    app = create_app()
    print()
    print("  Data directory: %s" % app.config["DATA_DIR"])
    print("  Worker key:     %s" % app.config["CONFIG"]["worker_key"])
    if app.config["CONFIG"].get("site_access_key"):
        print("  Site passcode:  set (UI is protected)")
    else:
        print("  Site passcode:  NOT set — set one before going public:")
        print("                   python app.py setup --site-key YOURKEY --force")
    print()
    print("Self-test:")
    ok = selftest_in_process(app)
    print()
    print("Next steps on PythonAnywhere:")
    print("  1. Web tab -> Add a new web app -> Manual configuration")
    print("  2. Set the source directory to: %s" % APP_ROOT)
    print("  3. Point the WSGI file at this snippet:")
    print()
    print("=" * 62)
    print(WSGI_TEMPLATE.replace("__ROOT__", str(APP_ROOT)).rstrip())
    print("=" * 62)
    print()
    print("  4. Reload the web app, then verify with:")
    print("     python app.py selftest --url https://YOURNAME.pythonanywhere.com")
    return 0 if ok else 1


def cmd_selftest(argv) -> int:
    """Verify an installation (in-process, or against a live URL)."""
    parser = argparse.ArgumentParser(prog="app.py selftest")
    parser.add_argument("--url", default="", help="base URL of a deployed site")
    parser.add_argument("--key", default="", help="site passcode, if set")
    args = parser.parse_args(argv)

    if args.url:
        if requests is None:
            print("error: --url needs the requests package (pip install requests)")
            return 2
        base = args.url.rstrip("/")
        headers = {"X-Site-Key": args.key} if args.key else {}
        checks = [
            ("GET /api/health", requests.get(base + "/api/health", headers=headers, timeout=20)),
            ("GET /api/auth/status", requests.get(base + "/api/auth/status", headers=headers, timeout=20)),
            ("GET /api/stats", requests.get(base + "/api/stats", headers=headers, timeout=20)),
            ("GET / (dashboard page)", requests.get(base + "/", headers=headers, timeout=20)),
        ]
        all_ok = True
        for name, response in checks:
            ok = response.status_code == 200
            all_ok = all_ok and ok
            print("  %s %s -> %s" % ("PASS" if ok else "FAIL", name, response.status_code))
        return 0 if all_ok else 1

    print("In-process self-test (no URL given):")
    return 0 if selftest_in_process(create_app()) else 1


def cmd_check(argv) -> int:
    """Validate the GPU worker environment (no jobs claimed)."""
    parser = argparse.ArgumentParser(prog="app.py check")
    parser.add_argument("--rvc-root", default=os.environ.get("RVS_RVC_ROOT", "./RVC"))
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args(argv)
    settings = {
        "rvc_root": args.rvc_root, "device": args.device, "gpu": args.gpu,
        "worker_id": "check",
    }
    return check_only(settings)


USAGE = """RVC Studio — single-file application

usage: python app.py [command] [options]

commands:
  serve               run the control server locally (default)
  setup               create config, self-test, print PythonAnywhere WSGI
                      options: --site-key KEY  --worker-key KEY  --quota-mb N
  selftest            verify the installation
                      options: --url https://your-site  --key SITEKEY
  check               validate a GPU worker machine
                      options: --rvc-root PATH  --device auto|cuda|cpu
  worker              start the GPU worker daemon (needs a GPU machine)
                      options: --control URL  --worker-key KEY  --rvc-root PATH
                               --gpu N  --worker-id NAME  --device auto|cuda|cpu
                               --poll-interval S  --timeout S

environment:
  RVS_CONFIG, RVS_DATA_DIR, RVS_WORKER_KEY, RVS_SITE_KEY, RVS_PORT, RVS_DEBUG,
  RVS_CONTROL_URL, RVS_RVC_ROOT, RVS_WORKDIR, RVS_WORKER_ID
"""


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("serve", "run"):
        return serve()
    command, rest = argv[0], argv[1:]
    if command == "setup":
        return cmd_setup(rest)
    if command == "selftest":
        return cmd_selftest(rest)
    if command == "check":
        return cmd_check(rest)
    if command == "worker":
        return run_worker_cli(rest)
    if command in ("help", "-h", "--help"):
        print(USAGE)
        return 0
    print("unknown command: %s\n" % command + USAGE)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
