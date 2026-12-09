"""Unified runtime environment resolver for Kaggle, Google Colab, and Local setups."""

from __future__ import annotations

import os
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RuntimeContext:
    """Resolved directories, device, git commit, and loaded YAML configs."""

    mode: str
    exp_root: Path
    data_dir: Path
    luma_dir: Path
    out_dir: Path
    device: str
    git_commit: str
    configs: dict[str, dict[str, Any]]


def detect_environment(requested_mode: str = "auto") -> str:
    """Detect runtime environment unless explicitly overridden."""
    mode = requested_mode.strip().lower()
    if mode in {"kaggle", "colab", "local"}:
        return mode
    if mode != "auto":
        raise ValueError(f"Unsupported ENV_MODE={requested_mode!r}; expected auto, kaggle, colab, or local.")
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/input").exists():
        return "kaggle"
    if "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists():
        return "colab"
    return "local"


def find_exp_root(start: Path | None = None) -> Path:
    """Locate experimentation/ root containing configs/datasets.yaml."""
    cwd = (start or Path.cwd()).resolve()
    module_root = Path(__file__).resolve().parents[2]
    for candidate in [cwd, cwd / "experimentation", cwd.parent, cwd.parent / "experimentation", module_root]:
        if (candidate / "configs" / "datasets.yaml").exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not locate experimentation/configs/datasets.yaml from current directory."
    )


def get_git_commit(exp_root: Path) -> str:
    """Return short git commit hash from exp_root or its parent if available, otherwise 'unknown'."""
    for candidate in (exp_root, exp_root.parent):
        try:
            out = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(candidate),
                stderr=subprocess.DEVNULL,
                text=True,
            )
            if out.strip():
                return out.strip()
        except Exception:
            continue
    return "unknown"


def set_deterministic(seed: int = 42) -> str:
    """Set Python, NumPy, and PyTorch deterministic seeds and return active device."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    device = "cpu"
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            device = "cuda"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return device


def load_all_configs(exp_root: Path) -> dict[str, dict[str, Any]]:
    """Load all five YAML configuration files under experimentation/configs/."""
    names = ["environment", "datasets", "search_space", "protocols", "preregistration"]
    loaded: dict[str, dict[str, Any]] = {}
    for name in names:
        path = exp_root / "configs" / f"{name}.yaml"
        with path.open("r", encoding="utf-8") as fh:
            loaded[name] = yaml.safe_load(fh)
    return loaded


def resolve_environment(
    mode: str = "auto",
    seed: int = 42,
    data_dir_override: str | None = None,
    out_dir_override: str | None = None,
) -> RuntimeContext:
    """Resolve environment paths, load configs, initialize deterministic seeds, and prepare out_dir."""
    exp_root = find_exp_root()
    repo_root = exp_root.parent
    active_mode = detect_environment(mode)
    configs = load_all_configs(exp_root)
    profile = configs["environment"]["profiles"][active_mode]

    def _to_path(raw: str) -> Path:
        p = Path(raw)
        if p.is_absolute():
            return p
        norm = raw.replace("\\", "/")
        if norm.startswith("experimentation/"):
            return (exp_root / norm[len("experimentation/") :]).resolve()
        return (repo_root / p).resolve()

    data_dir = Path(data_dir_override).resolve() if data_dir_override else _to_path(profile["data_dir"])
    luma_dir = _to_path(profile["luma_dir"])
    out_dir = Path(out_dir_override).resolve() if out_dir_override else _to_path(profile["out_dir"])

    if active_mode == "kaggle":
        kaggle_input = Path("/kaggle/input")
        if kaggle_input.exists():
            if data_dir_override is None and not data_dir.exists():
                for marker in ("CUB.mat", "Animal.npz", "Handwritten.mat", "team2-mv-datasets"):
                    hits = sorted(kaggle_input.rglob(marker))
                    if hits:
                        data_dir = hits[0] if hits[0].is_dir() else hits[0].parent
                        break
            if not luma_dir.exists():
                for marker in ("luma_id_frozen.npz", "team2-luma-frozen"):
                    hits = sorted(kaggle_input.rglob(marker))
                    if hits:
                        luma_dir = hits[0] if hits[0].is_dir() else hits[0].parent
                        break

    (out_dir / "raw_logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    device = set_deterministic(seed=seed)
    git_commit = get_git_commit(exp_root)

    return RuntimeContext(
        mode=active_mode,
        exp_root=exp_root,
        data_dir=data_dir,
        luma_dir=luma_dir,
        out_dir=out_dir,
        device=device,
        git_commit=git_commit,
        configs=configs,
    )
