"""Confirmatory multi-dataset statistical inference (Demsar 2006) and paired bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import friedmanchisquare, kendalltau, rankdata, spearmanr, wilcoxon


def paired_bootstrap_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute 1,000-fold paired bootstrap CI for mean(values_a - values_b)."""
    a = np.asarray(values_a, dtype=np.float64).reshape(-1)
    b = np.asarray(values_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Mismatched or empty arrays for paired bootstrap: {a.shape} vs {b.shape}")

    diffs = a - b
    n = diffs.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diffs[idx], axis=1)

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(boot_means, [low_q, high_q])
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_paired": int(n),
        "n_boot": int(n_boot),
    }


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> tuple[list[float], list[bool]]:
    """Step-down Holm-Bonferroni family-wise adjustment."""
    m = len(p_values)
    if m == 0:
        return [], []
    order = np.argsort(p_values)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        mult = float(m - rank_idx)
        candidate = min(1.0, float(p_values[orig_idx]) * mult)
        running_max = max(running_max, candidate)
        adj_sorted[rank_idx] = running_max

    adjusted = [0.0] * m
    rejected = [False] * m
    for rank_idx, orig_idx in enumerate(order):
        p_adj = float(adj_sorted[rank_idx])
        adjusted[int(orig_idx)] = p_adj
        rejected[int(orig_idx)] = bool(p_adj < alpha)
    return adjusted, rejected


def run_demsar_comparison(
    dataset_ids: list[str],
    method_names: list[str],
    score_matrix: np.ndarray,
    preregistered_pairs: list[tuple[str, str]],
    higher_is_better: bool = True,
    alpha: float = 0.05,
    max_pairs: int = 6,
    min_datasets: int = 6,
) -> dict[str, Any]:
    """Run omnibus Friedman test + Holm-Wilcoxon over <= 6 pre-registered pairs across >= 6 datasets."""
    mat = np.asarray(score_matrix, dtype=np.float64)
    n_ds, n_methods = mat.shape
    if n_ds != len(dataset_ids) or n_methods != len(method_names):
        raise ValueError("score_matrix shape does not match dataset_ids or method_names")
    if n_ds < min_datasets:
        raise ValueError(
            f"Confirmatory Wilcoxon requires at least {min_datasets} datasets (got {n_ds}); "
            "minimum statistical fallback is 6 (never 4)."
        )
    if len(preregistered_pairs) > max_pairs:
        raise ValueError(
            f"Got {len(preregistered_pairs)} comparisons, exceeding pre-registered cap of {max_pairs} pairs/RQ."
        )
    if not np.isfinite(mat).all():
        raise ValueError("score_matrix contains NaN or Inf values")

    # Rank per dataset (rank 1 = best)
    ranks = np.zeros_like(mat)
    for row_idx in range(n_ds):
        vals = -mat[row_idx] if higher_is_better else mat[row_idx]
        ranks[row_idx] = rankdata(vals, method="average")
    mean_ranks = {m: float(np.mean(ranks[:, col_idx])) for col_idx, m in enumerate(method_names)}

    if n_methods >= 3:
        try:
            friedman_stat, friedman_p = friedmanchisquare(*[mat[:, j] for j in range(n_methods)])
        except ValueError:
            friedman_stat, friedman_p = float("nan"), 1.0
    else:
        friedman_stat, friedman_p = float("nan"), float("nan")

    method_to_idx = {m: i for i, m in enumerate(method_names)}
    raw_pvals: list[float] = []
    pair_stats: list[dict[str, Any]] = []

    for m_a, m_b in preregistered_pairs:
        if m_a not in method_to_idx or m_b not in method_to_idx:
            raise KeyError(f"Pre-registered pair ({m_a}, {m_b}) missing from method_names={method_names}")
        vec_a = mat[:, method_to_idx[m_a]]
        vec_b = mat[:, method_to_idx[m_b]]
        diffs = vec_a - vec_b
        if np.allclose(diffs, 0.0):
            stat_w, p_raw = 0.0, 1.0
        else:
            res = wilcoxon(vec_a, vec_b, zero_method="wilcox", alternative="two-sided")
            stat_w, p_raw = float(res.statistic), float(res.pvalue)
        boot = paired_bootstrap_ci(vec_a, vec_b, n_boot=1000, seed=42, alpha=alpha)
        raw_pvals.append(p_raw)
        pair_stats.append(
            {
                "method_a": m_a,
                "method_b": m_b,
                "wilcoxon_stat": stat_w,
                "p_raw": p_raw,
                "mean_diff_a_minus_b": boot["mean_diff"],
                "bootstrap_ci95": [boot["ci_low"], boot["ci_high"]],
            }
        )

    adj_pvals, rejected = holm_bonferroni(raw_pvals, alpha=alpha)
    for rec, p_adj, rej in zip(pair_stats, adj_pvals, rejected):
        rec["p_holm"] = p_adj
        rec["reject_null"] = rej

    return {
        "confirmatory": True,
        "n_datasets": n_ds,
        "datasets": list(dataset_ids),
        "n_methods": n_methods,
        "higher_is_better": higher_is_better,
        "mean_ranks": mean_ranks,
        "friedman_stat": float(friedman_stat),
        "friedman_p": float(friedman_p),
        "alpha": float(alpha),
        "holm_pairs": pair_stats,
    }


def evaluate_protocol_ranking_sensitivity(
    method_names: list[str],
    scores_p1: np.ndarray,
    scores_p2: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """RQ3: Kendall tau & Spearman rho comparing method rankings between P1 and P2."""
    s1 = np.asarray(scores_p1, dtype=np.float64).reshape(-1)
    s2 = np.asarray(scores_p2, dtype=np.float64).reshape(-1)
    if s1.shape != s2.shape or s1.size != len(method_names):
        raise ValueError("Ranking vector lengths must match method_names")

    tau, tau_p = kendalltau(s1, s2)
    rho, rho_p = spearmanr(s1, s2)

    rng = np.random.default_rng(seed)
    boot_taus: list[float] = []
    n = s1.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        t_val, _ = kendalltau(s1[idx], s2[idx])
        if np.isfinite(t_val):
            boot_taus.append(float(t_val))

    if boot_taus:
        ci_low, ci_high = np.percentile(boot_taus, [2.5, 97.5])
    else:
        ci_low, ci_high = float("nan"), float("nan")

    return {
        "methods": list(method_names),
        "kendall_tau": float(tau),
        "kendall_p": float(tau_p),
        "kendall_tau_ci95": [float(ci_low), float(ci_high)],
        "spearman_rho": float(rho),
        "spearman_p": float(rho_p),
    }
