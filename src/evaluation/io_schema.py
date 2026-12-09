"""Deterministic JSON + per-sample .npz I/O schema writer and validator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_VERSION = "1.0.0"

REQUIRED_JSON_KEYS = (
    "schema_version",
    "dataset",
    "method",
    "arm",
    "split_seed",
    "train_seed",
    "protocol",
    "rate",
    "sigma",
    "git_commit",
    "runtime_sec",
    "metrics",
    "exploratory",
)

REQUIRED_NPZ_KEYS = ("y_true", "y_pred", "probs", "uncertainty", "is_conflict")


@dataclass(frozen=True)
class RunRecord:
    """In-memory handle for a validated summary JSON + per-sample .npz pair."""

    json_path: Path
    npz_path: Path
    summary: dict[str, Any]


def build_protocol_tag(protocol: str, rate: float = 0.0, sigma: float | None = None) -> str:
    """Canonical filename stem for a protocol condition."""
    if protocol == "clean":
        return "clean"
    if protocol == "P4_natural_disagreement":
        return "P4_natural"
    if protocol == "DS9_OOD":
        return "ds9_ood"
    if sigma is not None:
        return f"{protocol}_r{rate:.2f}_s{sigma:.2f}"
    return f"{protocol}_r{rate:.2f}"


def get_run_artifact_paths(
    raw_logs_dir: Path,
    dataset: str,
    method: str,
    arm: str,
    split_seed: int,
    train_seed: int,
    protocol: str,
    rate: float = 0.0,
    sigma: float | None = None,
) -> tuple[Path, Path]:
    """Deterministic paths for summary JSON and per-sample .npz files."""
    tag = build_protocol_tag(protocol=protocol, rate=rate, sigma=sigma)
    base_dir = raw_logs_dir / dataset / method / arm / f"split_{split_seed}_seed_{train_seed}"
    return base_dir / f"{tag}.json", base_dir / f"{tag}.npz"


def save_run_artifacts(
    raw_logs_dir: Path,
    dataset: str,
    method: str,
    arm: str,
    split_seed: int,
    train_seed: int,
    protocol: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    uncertainty: np.ndarray,
    is_conflict: np.ndarray,
    metrics: dict[str, float],
    rate: float = 0.0,
    sigma: float | None = None,
    git_commit: str = "unknown",
    runtime_sec: float = 0.0,
    n_params: int = 0,
    exploratory: dict[str, Any] | None = None,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> tuple[Path, Path]:
    """Write summary JSON and compressed per-sample .npz, then validate both on disk."""
    json_path, npz_path = get_run_artifact_paths(
        raw_logs_dir=raw_logs_dir,
        dataset=dataset,
        method=method,
        arm=arm,
        split_seed=split_seed,
        train_seed=train_seed,
        protocol=protocol,
        rate=rate,
        sigma=sigma,
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)

    y_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p_arr = np.asarray(probs, dtype=np.float32)
    u_arr = np.asarray(uncertainty, dtype=np.float32).reshape(-1)
    c_arr = np.asarray(is_conflict, dtype=bool).reshape(-1)
    y_pred = np.argmax(p_arr, axis=1).astype(np.int64)

    npz_payload: dict[str, np.ndarray] = {
        "y_true": y_arr,
        "y_pred": y_pred,
        "probs": p_arr,
        "uncertainty": u_arr,
        "is_conflict": c_arr,
    }
    if extra_arrays:
        for key, val in extra_arrays.items():
            npz_payload[key] = np.asarray(val)

    np.savez_compressed(str(npz_path), **npz_payload)

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "method": method,
        "arm": arm,
        "split_seed": int(split_seed),
        "train_seed": int(train_seed),
        "protocol": protocol,
        "rate": float(rate),
        "sigma": None if sigma is None else float(sigma),
        "git_commit": git_commit,
        "runtime_sec": float(runtime_sec),
        "n_params": int(n_params),
        "n_samples": int(y_arr.shape[0]),
        "n_classes": int(p_arr.shape[1]),
        "npz_file": npz_path.name,
        "metrics": {k: float(v) for k, v in metrics.items()},
        "exploratory": exploratory or {},
    }
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    validate_run_artifacts(json_path, npz_path)
    return json_path, npz_path


def validate_run_artifacts(json_path: Path, npz_path: Path) -> dict[str, Any]:
    """Validate summary JSON and per-sample .npz schema, shapes, and finiteness."""
    if not json_path.exists():
        raise FileNotFoundError(f"Missing summary JSON: {json_path}")
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing per-sample .npz: {npz_path}")

    with json_path.open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    missing_json = [k for k in REQUIRED_JSON_KEYS if k not in summary]
    if missing_json:
        raise ValueError(f"{json_path.name} missing required JSON keys: {missing_json}")

    with np.load(str(npz_path), allow_pickle=False) as data:
        missing_npz = [k for k in REQUIRED_NPZ_KEYS if k not in data]
        if missing_npz:
            raise ValueError(f"{npz_path.name} missing required .npz keys: {missing_npz}")

        n = int(data["y_true"].shape[0])
        if int(data["y_pred"].shape[0]) != n or int(data["uncertainty"].shape[0]) != n or int(data["is_conflict"].shape[0]) != n:
            raise ValueError(f"{npz_path.name} array lengths do not match N={n}")
        if data["probs"].ndim != 2 or int(data["probs"].shape[0]) != n:
            raise ValueError(f"{npz_path.name} probs shape {data['probs'].shape} invalid for N={n}")
        if not np.isfinite(data["probs"]).all():
            raise ValueError(f"{npz_path.name} contains non-finite probs")
        if not np.isfinite(data["uncertainty"]).all():
            raise ValueError(f"{npz_path.name} contains non-finite uncertainty")

    return summary


def load_run_arrays(npz_path: Path) -> dict[str, np.ndarray]:
    """Load all arrays from a validated per-sample .npz file."""
    with np.load(str(npz_path), allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}
