"""Train-only per-view feature scalers (equal-budget StandardScaler & repo MinMax)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


ScalerMode = Literal["StandardScaler", "minmax", "repo_published", "none"]


@dataclass(frozen=True)
class ViewScaler:
    """Affine per-feature scaler fit strictly on the training split."""

    mode: str
    offset: np.ndarray
    scale: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if self.mode == "none":
            return arr.copy()
        return ((arr - self.offset) / self.scale).astype(np.float32, copy=False)


def _fit_single_view(train_x: np.ndarray, mode: str) -> ViewScaler:
    arr = np.asarray(train_x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D view array, got shape {arr.shape}")

    if mode == "StandardScaler":
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        std = np.where(std <= 1e-12, 1.0, std)
        return ViewScaler(mode=mode, offset=mean.astype(np.float32), scale=std.astype(np.float32))

    if mode in {"minmax", "repo_published"}:
        vmin = np.min(arr, axis=0)
        vmax = np.max(arr, axis=0)
        span = vmax - vmin
        span = np.where(span <= 1e-12, 1.0, span)
        return ViewScaler(mode=mode, offset=vmin.astype(np.float32), scale=span.astype(np.float32))

    if mode == "none":
        d = arr.shape[1]
        return ViewScaler(
            mode="none",
            offset=np.zeros(d, dtype=np.float32),
            scale=np.ones(d, dtype=np.float32),
        )

    raise ValueError(f"Unsupported scaler mode: {mode!r}")


def fit_view_scalers(train_views: list[np.ndarray], mode: ScalerMode = "StandardScaler") -> list[ViewScaler]:
    """Fit one scaler per view strictly on training data."""
    return [_fit_single_view(v, mode=mode) for v in train_views]


def transform_views(views: list[np.ndarray], scalers: list[ViewScaler]) -> list[np.ndarray]:
    """Apply pre-fitted per-view scalers without re-fitting."""
    if len(views) != len(scalers):
        raise ValueError(f"View count {len(views)} != scaler count {len(scalers)}")
    return [sc.transform(v) for v, sc in zip(views, scalers)]


def fit_transform_splits(
    train_views: list[np.ndarray],
    eval_splits: dict[str, list[np.ndarray]],
    mode: ScalerMode = "StandardScaler",
) -> tuple[list[np.ndarray], dict[str, list[np.ndarray]], list[ViewScaler]]:
    """Fit scalers strictly on train_views and transform train + all evaluation splits."""
    scalers = fit_view_scalers(train_views, mode=mode)
    scaled_train = transform_views(train_views, scalers)
    scaled_eval = {name: transform_views(vlist, scalers) for name, vlist in eval_splits.items()}
    return scaled_train, scaled_eval, scalers
