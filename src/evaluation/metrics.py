"""Evaluation metrics for RQ1-RQ4: calibration, selective risk, conflict detection, and ranking."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve


def compute_accuracy(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    preds = np.argmax(np.asarray(probs), axis=1)
    return float(np.mean(preds == y))


def compute_nll(y_true: np.ndarray, probs: np.ndarray, eps: float = 1e-12) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    p_true = np.clip(p[np.arange(len(y)), y], eps, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Multiclass Brier score: mean over samples of sum_k (p_ik - 1[y_i == k])^2."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n, k = p.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """15-bin equal-width Expected Calibration Error over max predicted confidence."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for b in range(n_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(np.sum(in_bin))
        if count > 0:
            acc_bin = float(np.mean(accuracies[in_bin]))
            conf_bin = float(np.mean(confidences[in_bin]))
            ece += (float(count) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_selective_risk_and_aurc(
    y_true: np.ndarray,
    probs: np.ndarray,
    uncertainty: np.ndarray,
    coverage_target: float = 0.80,
) -> dict[str, float]:
    """Compute AURC and selective risk at fixed coverage (R_80) with tie-invariant grouping.

    Samples are ordered from lowest to highest uncertainty. Tied uncertainty groups
    contribute their exact group-average error rate across the covered span so discrete
    scores (e.g., B4 set size or B5 pairwise disagreement) remain deterministic.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    u = np.asarray(uncertainty, dtype=np.float64).reshape(-1)
    n = int(len(y))
    if n == 0:
        raise ValueError("Cannot compute selective risk on empty array")

    errors = (np.argmax(p, axis=1) != y).astype(np.float64)
    unique_u, inverse = np.unique(u, return_inverse=True)

    # Sort groups in ascending order of uncertainty (np.unique already sorts unique_u)
    cov_points = [0.0]
    cum_err_points = [0.0]
    cum_n = 0
    cum_err = 0.0
    for g_idx in range(len(unique_u)):
        mask = inverse == g_idx
        g_count = int(np.sum(mask))
        g_err = float(np.sum(errors[mask]))
        # Interpolate linearly inside tied groups by adding group endpoint
        cum_n += g_count
        cum_err += g_err
        cov_points.append(float(cum_n) / float(n))
        cum_err_points.append(cum_err / float(n))

    cov_arr = np.asarray(cov_points, dtype=np.float64)
    cum_err_arr = np.asarray(cum_err_points, dtype=np.float64)

    # Fine grid integration for AURC = int_0^1 R(phi) d_phi avoiding 0/0 at phi=0
    grid = np.linspace(1.0 / float(n), 1.0, max(n, 500))
    cum_err_at_grid = np.interp(grid, cov_arr, cum_err_arr)
    risk_at_grid = cum_err_at_grid / grid
    aurc = float(np.trapezoid(risk_at_grid, grid) if hasattr(np, "trapezoid") else np.trapz(risk_at_grid, grid))

    target_cum_err = float(np.interp(coverage_target, cov_arr, cum_err_arr))
    risk_at_target = target_cum_err / float(coverage_target)

    return {
        "aurc": aurc,
        "r_80": float(risk_at_target),
        "coverage_target": float(coverage_target),
    }


def compute_conflict_detection(is_conflict: np.ndarray, uncertainty: np.ndarray) -> dict[str, float]:
    """Compute AUROC and FPR95 separating conflicting (True) from clean (False) instances."""
    labels = np.asarray(is_conflict, dtype=bool).astype(np.int64)
    scores = np.asarray(uncertainty, dtype=np.float64).reshape(-1)
    if np.unique(labels).size < 2:
        return {"auroc": float("nan"), "fpr95": float("nan")}

    auroc = float(roc_auc_score(labels, scores))
    fpr, tpr, _ = roc_curve(labels, scores)
    valid = np.flatnonzero(tpr >= 0.95)
    fpr95 = float(fpr[valid[0]]) if valid.size > 0 else 1.0
    return {"auroc": auroc, "fpr95": fpr95}


def compute_conformal_stats(y_true: np.ndarray, pred_sets: np.ndarray) -> dict[str, float]:
    """Empirical coverage and mean prediction-set size for B4."""
    y = np.asarray(y_true, dtype=np.int64)
    sets = np.asarray(pred_sets, dtype=bool)
    covered = sets[np.arange(len(y)), y]
    return {
        "empirical_coverage": float(np.mean(covered)),
        "mean_set_size": float(np.mean(np.sum(sets, axis=1))),
    }


def compute_ranking_correlation(scores_a: np.ndarray, scores_b: np.ndarray) -> dict[str, float]:
    """Compute Kendall's tau-b and Spearman's rho between two protocol ranking vectors."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    tau, tau_p = kendalltau(a, b)
    rho, rho_p = spearmanr(a, b)
    return {
        "kendall_tau": float(tau),
        "kendall_p": float(tau_p),
        "spearman_rho": float(rho),
        "spearman_p": float(rho_p),
    }


def compute_full_run_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    uncertainty: np.ndarray,
    is_conflict: np.ndarray | None = None,
    pred_sets: np.ndarray | None = None,
    ece_bins: int = 15,
    coverage_target: float = 0.80,
) -> dict[str, float]:
    """Compute the full RQ1-RQ4 metric dictionary for one evaluation condition."""
    sel = compute_selective_risk_and_aurc(y_true, probs, uncertainty, coverage_target=coverage_target)
    out: dict[str, float] = {
        "accuracy": compute_accuracy(y_true, probs),
        "ece": compute_ece(y_true, probs, n_bins=ece_bins),
        "nll": compute_nll(y_true, probs),
        "brier": compute_brier_score(y_true, probs),
        "aurc": sel["aurc"],
        "r_80": sel["r_80"],
    }
    if is_conflict is not None and np.unique(np.asarray(is_conflict, dtype=bool)).size == 2:
        cd = compute_conflict_detection(is_conflict, uncertainty)
        out["auroc"] = cd["auroc"]
        out["fpr95"] = cd["fpr95"]
    if pred_sets is not None:
        cs = compute_conformal_stats(y_true, pred_sets)
        out["conformal_coverage"] = cs["empirical_coverage"]
        out["conformal_mean_set_size"] = cs["mean_set_size"]
    return out
