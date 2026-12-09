"""Zero-training post-hoc wrappers on B1: B4 (Split Conformal) and B5 (Pairwise Disagreement + JSD)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled softmax."""
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def predictive_entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Shannon entropy H(p) in nats per sample."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def fit_shared_temperature(val_logits_by_view: Sequence[np.ndarray], val_y: np.ndarray) -> float:
    """Fit a single shared temperature T > 0 on val_tune minimizing late-fusion NLL."""
    y_idx = np.asarray(val_y, dtype=np.int64)
    n = len(y_idx)

    def _nll(log_t: float) -> float:
        temp = float(np.exp(log_t))
        probs = np.mean([softmax_np(z, temperature=temp) for z in val_logits_by_view], axis=0)
        p_true = np.clip(probs[np.arange(n), y_idx], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(_nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def fit_per_view_temperatures(val_logits_by_view: Sequence[np.ndarray], val_y: np.ndarray) -> list[float]:
    """Fit one temperature T^v > 0 per view independently on val_tune (B1-PV)."""
    return [fit_shared_temperature([logits], val_y) for logits in val_logits_by_view]


@dataclass(frozen=True)
class ConformalPredictionResult:
    """Prediction sets and uncertainty scores (set cardinality) from B4."""

    pred_sets: np.ndarray       # bool (N, K)
    set_sizes: np.ndarray       # int (N,)
    quantile_threshold: float
    alpha: float


class B4SplitConformal:
    """B4: Split-conformal wrapper calibrated strictly on the untouched 10% val_cal split."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.q_hat: float | None = None

    def calibrate(self, val_cal_probs: np.ndarray, val_cal_y: np.ndarray) -> float:
        """Fit finite-sample split-conformal quantile q_hat strictly on val_cal."""
        probs = np.asarray(val_cal_probs, dtype=np.float64)
        y = np.asarray(val_cal_y, dtype=np.int64)
        n_cal = int(y.shape[0])
        if probs.shape[0] != n_cal:
            raise ValueError(f"val_cal_probs rows {probs.shape[0]} != val_cal_y length {n_cal}")

        scores = 1.0 - probs[np.arange(n_cal), y]
        level = min(1.0, np.ceil((n_cal + 1) * (1.0 - self.alpha)) / float(n_cal))
        # Finite-sample upper quantile via sorted order statistic
        sorted_scores = np.sort(scores)
        rank = int(np.ceil(level * n_cal)) - 1
        rank = max(0, min(rank, n_cal - 1))
        self.q_hat = float(sorted_scores[rank])
        return self.q_hat

    def predict(self, probs: np.ndarray) -> ConformalPredictionResult:
        if self.q_hat is None:
            raise RuntimeError("B4SplitConformal must be calibrated on val_cal before calling predict()")
        p = np.asarray(probs, dtype=np.float64)
        nonconformity = 1.0 - p
        pred_sets = nonconformity <= self.q_hat
        set_sizes = np.sum(pred_sets, axis=1).astype(np.int64)
        return ConformalPredictionResult(
            pred_sets=pred_sets,
            set_sizes=set_sizes,
            quantile_threshold=self.q_hat,
            alpha=self.alpha,
        )


@dataclass(frozen=True)
class DisagreementResult:
    """Training-free between-view disagreement scores (B5)."""

    pairwise_disagreement: np.ndarray   # Primary B5 score in [0, 1]
    mean_pairwise_jsd: np.ndarray       # Continuous pairwise JSD in [0, log(2)]
    multiview_jsd: np.ndarray           # Generalized JSD = H(mean p) - mean H(p_v)


def compute_b5_disagreement(view_probs: list[np.ndarray], eps: float = 1e-12) -> DisagreementResult:
    """Compute training-free pairwise prediction disagreement and JSD from B1 per-view heads."""
    n_views = len(view_probs)
    if n_views < 2:
        raise ValueError("B5 disagreement requires at least 2 views")

    probs_list = [np.clip(np.asarray(p, dtype=np.float64), eps, 1.0) for p in view_probs]
    probs_list = [p / np.sum(p, axis=1, keepdims=True) for p in probs_list]
    preds = [np.argmax(p, axis=1) for p in probs_list]
    n_samples = probs_list[0].shape[0]

    disagree_sum = np.zeros(n_samples, dtype=np.float64)
    jsd_sum = np.zeros(n_samples, dtype=np.float64)
    n_pairs = 0

    for i in range(n_views):
        for j in range(i + 1, n_views):
            disagree_sum += (preds[i] != preds[j]).astype(np.float64)
            m_ij = 0.5 * (probs_list[i] + probs_list[j])
            kl_i = np.sum(probs_list[i] * (np.log(probs_list[i]) - np.log(m_ij)), axis=1)
            kl_j = np.sum(probs_list[j] * (np.log(probs_list[j]) - np.log(m_ij)), axis=1)
            jsd_sum += 0.5 * (kl_i + kl_j)
            n_pairs += 1

    mean_probs = np.mean(probs_list, axis=0)
    mv_jsd = np.maximum(0.0, predictive_entropy(mean_probs, eps=eps) - np.mean([predictive_entropy(p, eps=eps) for p in probs_list], axis=0))

    return DisagreementResult(
        pairwise_disagreement=disagree_sum / float(n_pairs),
        mean_pairwise_jsd=jsd_sum / float(n_pairs),
        multiview_jsd=mv_jsd,
    )
