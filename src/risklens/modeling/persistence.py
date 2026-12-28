"""Save and load fitted model pipelines with their training metadata.

Each model is written as ``<config_id>.joblib`` (the fitted preprocessing +
classifier pipeline) with a ``<config_id>.json`` sidecar holding everything
needed to reproduce and audit it: configuration, hyperparameters, input
features and model-matrix columns, data fingerprints, seed, timings,
validation metrics and package versions. Artifacts live under ``models/``,
which is git-ignored.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np

from risklens import config

PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib", "pyarrow")


def environment_info() -> dict:
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "packages": versions, "git_commit": git_commit()}


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.PROJECT_ROOT,
                             capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return str(v)


def model_matrix_columns(pipe) -> list[str]:
    return [str(c) for c in pipe.named_steps["preprocess"].get_feature_names_out()]


def save_model(pipe, directory: Path, name: str, meta: dict) -> dict:
    """Write ``name.joblib`` and ``name.json``; returns the metadata written."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.joblib"
    joblib.dump(pipe, path, compress=3)
    full = {
        "name": name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "artifact": path.name,
        "artifact_sha256": file_sha256(path),
        "artifact_bytes": path.stat().st_size,
        "input_features": [str(c) for c in pipe.named_steps["preprocess"].feature_names_in_],
        "model_matrix_columns": model_matrix_columns(pipe),
        "random_seed": config.RANDOM_SEED,
        "environment": environment_info(),
        **meta,
    }
    full = _jsonable(full)
    (directory / f"{name}.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    return full


def load_model(path: Path, verify: bool = True):
    """Load a saved pipeline; with ``verify`` the file hash must match its sidecar."""
    path = Path(path)
    sidecar = path.with_suffix(".json")
    if verify and sidecar.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta.get("artifact_sha256") != file_sha256(path):
            raise ValueError(f"{path.name} does not match the hash in {sidecar.name}")
    return joblib.load(path)
