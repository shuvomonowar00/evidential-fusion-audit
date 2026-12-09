"""Exploratory Stage 4 mechanistic diagnostic probes (Probes 1-4).

All outputs from this module are strictly exploratory diagnostics and are tagged
`exploratory: True` so they are never pooled into confirmatory Holm-Bonferroni tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.metrics import (
    compute_accuracy,
    compute_brier_score,
    compute_ece,
    compute_nll,
    compute_selective_risk_and_aurc,
)


def compute_probe1_evidence_scale(
    strengths_clean_by_view: list[np.ndarray],
    strengths_conflict_by_view: list[np.ndarray],
) -> dict[str, Any]:
    """Probe 1: rho_scale^v = E[S_conflict^v] / E[S_clean^v], S^v = sum_k alpha_k^v."""
    if len(strengths_clean_by_view) != len(strengths_conflict_by_view):
        raise ValueError("View count mismatch between clean and conflict strengths")

    ratios: list[float] = []
    mean_clean: list[float] = []
    mean_conflict: list[float] = []
    for s_c, s_x in zip(strengths_clean_by_view, strengths_conflict_by_view):
        mc = float(np.mean(np.asarray(s_c, dtype=np.float64)))
        mx = float(np.mean(np.asarray(s_x, dtype=np.float64)))
        mean_clean.append(mc)
        mean_conflict.append(mx)
        ratios.append(mx / max(mc, 1e-12))

    return {
        "exploratory": True,
        "probe": "probe_1_evidence_scale",
        "rho_scale_per_view": ratios,
        "mean_rho_scale": float(np.mean(ratios)),
        "max_rho_scale": float(np.max(ratios)),
        "mean_strength_clean": mean_clean,
        "mean_strength_conflict": mean_conflict,
    }


def _spread_stats(arr: np.ndarray) -> dict[str, float]:
    vals = np.asarray(arr, dtype=np.float64).reshape(-1)
    q25, q50, q75, q95 = np.percentile(vals, [25.0, 50.0, 75.0, 95.0])
    return {
        "mean": float(np.mean(vals)),
        "median": float(q50),
        "iqr": float(q75 - q25),
        "p95": float(q95),
        "max": float(np.max(vals)),
    }


def compute_probe2_dempster_spread(
    belief_masses_by_view: list[np.ndarray],
    sing_threshold: float = 1e-4,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Probe 2: Full spread (median, IQR, p95, max) of pairwise C & K = 1/(1-C+eps) + r_sing."""
    n_views = len(belief_masses_by_view)
    if n_views < 2:
        raise ValueError("Probe 2 requires at least 2 views")

    b_list = [np.asarray(b, dtype=np.float64) for b in belief_masses_by_view]
    pair_c: list[np.ndarray] = []
    for i in range(n_views):
        sum_bi = np.sum(b_list[i], axis=1)
        for j in range(i + 1, n_views):
            sum_bj = np.sum(b_list[j], axis=1)
            agree_bb = np.sum(b_list[i] * b_list[j], axis=1)
            c_ij = np.clip(sum_bi * sum_bj - agree_bb, 0.0, 1.0)
            pair_c.append(c_ij)

    c_stack = np.stack(pair_c, axis=1)  # (N, n_pairs)
    k_stack = 1.0 / (1.0 - c_stack + eps)
    c_mean_per_sample = np.mean(c_stack, axis=1)
    c_max_per_sample = np.max(c_stack, axis=1)
    k_max_per_sample = np.max(k_stack, axis=1)
    r_sing = float(np.mean(c_max_per_sample > (1.0 - sing_threshold)))

    return {
        "exploratory": True,
        "probe": "probe_2_dempster_conflict_spread",
        "n_pairs": len(pair_c),
        "C_mean_spread": _spread_stats(c_mean_per_sample),
        "C_max_spread": _spread_stats(c_max_per_sample),
        "K_max_spread": _spread_stats(k_max_per_sample),
        "r_sing_1e-4": r_sing,
    }


def _dempster_combine_two(b1: np.ndarray, u1: np.ndarray, b2: np.ndarray, u2: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """TMC reduced Dempster combination rule between two Subjective Logic opinions."""
    u1_col = u1.reshape(-1, 1)
    u2_col = u2.reshape(-1, 1)
    sum_b1 = np.sum(b1, axis=1, keepdims=True)
    sum_b2 = np.sum(b2, axis=1, keepdims=True)
    agree = np.sum(b1 * b2, axis=1, keepdims=True)
    c_conflict = np.clip(sum_b1 * sum_b2 - agree, 0.0, 1.0 - eps)
    denom = 1.0 - c_conflict
    b_fused = (b1 * b2 + b1 * u2_col + b2 * u1_col) / denom
    u_fused = (u1_col * u2_col) / denom
    return b_fused, u_fused.reshape(-1)


def _averaging_fusion(b_list: list[np.ndarray], u_list: list[np.ndarray], eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Josang (2010) / RCML multi-source averaging belief fusion."""
    v = len(b_list)
    b_stack = np.stack(b_list, axis=0)  # (V, N, K)
    u_stack = np.stack(u_list, axis=0)  # (V, N)
    # Product of all u_j for j != i
    prod_u = np.prod(np.clip(u_stack, eps, 1.0), axis=0)  # (N,)
    u_safe = np.clip(u_stack, eps, 1.0)
    weights = prod_u[None, :] / u_safe  # (V, N)
    denom = np.sum(weights, axis=0)     # (N,)
    b_fused = np.sum(b_stack * weights[:, :, None], axis=0) / np.maximum(denom[:, None], eps)
    u_fused = (float(v) * prod_u) / np.maximum(denom, eps)
    return b_fused, u_fused


def _cumulative_fusion(b_list: list[np.ndarray], u_list: list[np.ndarray], eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Josang (2010) multi-source cumulative belief fusion."""
    v = len(b_list)
    b_stack = np.stack(b_list, axis=0)
    u_stack = np.clip(np.stack(u_list, axis=0), eps, 1.0)
    prod_u = np.prod(u_stack, axis=0)
    weights = prod_u[None, :] / u_stack
    denom = np.sum(weights, axis=0) - float(v - 1) * prod_u
    b_fused = np.sum(b_stack * weights[:, :, None], axis=0) / np.maximum(denom[:, None], eps)
    u_fused = prod_u / np.maximum(denom, eps)
    return b_fused, u_fused


def _discounted_averaging_fusion(b_list: list[np.ndarray], u_list: list[np.ndarray], eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Conflict-discounted belief fusion (DBF-style discounting prior to averaging)."""
    v = len(b_list)
    discounted_b: list[np.ndarray] = []
    discounted_u: list[np.ndarray] = []
    for i in range(v):
        conflicts = []
        sum_bi = np.sum(b_list[i], axis=1)
        for j in range(v):
            if i == j:
                continue
            sum_bj = np.sum(b_list[j], axis=1)
            agree = np.sum(b_list[i] * b_list[j], axis=1)
            conflicts.append(np.clip(sum_bi * sum_bj - agree, 0.0, 1.0))
        reliability = np.clip(1.0 - np.mean(conflicts, axis=0), eps, 1.0)
        b_disc = b_list[i] * reliability[:, None]
        u_disc = np.clip(1.0 - np.sum(b_disc, axis=1), 0.0, 1.0)
        discounted_b.append(b_disc)
        discounted_u.append(u_disc)
    return _averaging_fusion(discounted_b, discounted_u, eps=eps)


def compute_probe3_fusion_isolation(
    view_alphas_tmc: list[np.ndarray],
    view_probs_b1: list[np.ndarray],
    y_true: np.ndarray,
    view_counts: tuple[int, ...] = (2, 3, 4, 5, 6),
    ece_bins: int = 15,
) -> dict[str, Any]:
    """Probe 3: Fixed-backbone fusion-rule sweep across V=2..max_V using TMC & B1 heads."""
    max_v = min(len(view_alphas_tmc), len(view_probs_b1))
    y = np.asarray(y_true, dtype=np.int64)
    n_classes = int(view_alphas_tmc[0].shape[1])

    # Precompute TMC beliefs & vacuities per view: alpha = e + 1, S = sum(alpha)
    b_tmc: list[np.ndarray] = []
    u_tmc: list[np.ndarray] = []
    for alpha in view_alphas_tmc:
        a = np.asarray(alpha, dtype=np.float64)
        e = np.maximum(a - 1.0, 0.0)
        s = np.sum(e + 1.0, axis=1, keepdims=True)
        b_tmc.append(e / s)
        u_tmc.append((float(n_classes) / s).reshape(-1))

    records: list[dict[str, Any]] = []
    for v_cnt in view_counts:
        if v_cnt > max_v or v_cnt < 2:
            continue

        # 1) Dempster
        bf, uf = b_tmc[0], u_tmc[0]
        for idx in range(1, v_cnt):
            bf, uf = _dempster_combine_two(bf, uf, b_tmc[idx], u_tmc[idx])
        evid_rules: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "Dempster": (bf, uf),
            "Averaging": _averaging_fusion(b_tmc[:v_cnt], u_tmc[:v_cnt]),
            "Cumulative": _cumulative_fusion(b_tmc[:v_cnt], u_tmc[:v_cnt]),
            "Discounted": _discounted_averaging_fusion(b_tmc[:v_cnt], u_tmc[:v_cnt]),
        }

        for rule_name, (b_out, u_out) in evid_rules.items():
            probs_out = b_out + u_out.reshape(-1, 1) / float(n_classes)
            probs_out = probs_out / np.sum(probs_out, axis=1, keepdims=True)
            sel = compute_selective_risk_and_aurc(y, probs_out, u_out)
            records.append(
                {
                    "n_views": int(v_cnt),
                    "rule": rule_name,
                    "head_source": "TMC",
                    "accuracy": compute_accuracy(y, probs_out),
                    "ece": compute_ece(y, probs_out, n_bins=ece_bins),
                    "nll": compute_nll(y, probs_out),
                    "brier": compute_brier_score(y, probs_out),
                    "aurc": sel["aurc"],
                    "r_80": sel["r_80"],
                    "mean_vacuity": float(np.mean(u_out)),
                }
            )

        # 2) Softmax Mean & Product using B1 heads
        p_sub = [np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0) for p in view_probs_b1[:v_cnt]]
        p_mean = np.mean(p_sub, axis=0)
        p_prod_raw = np.prod(p_sub, axis=0)
        p_prod = p_prod_raw / np.sum(p_prod_raw, axis=1, keepdims=True)

        for rule_name, p_out in [("Softmax_Mean", p_mean), ("Softmax_Product", p_prod)]:
            ent = -np.sum(np.clip(p_out, 1e-12, 1.0) * np.log(np.clip(p_out, 1e-12, 1.0)), axis=1)
            sel = compute_selective_risk_and_aurc(y, p_out, ent)
            records.append(
                {
                    "n_views": int(v_cnt),
                    "rule": rule_name,
                    "head_source": "B1",
                    "accuracy": compute_accuracy(y, p_out),
                    "ece": compute_ece(y, p_out, n_bins=ece_bins),
                    "nll": compute_nll(y, p_out),
                    "brier": compute_brier_score(y, p_out),
                    "aurc": sel["aurc"],
                    "r_80": sel["r_80"],
                    "mean_entropy": float(np.mean(ent)),
                }
            )

    return {
        "exploratory": True,
        "probe": "probe_3_fusion_isolation",
        "records": records,
    }


def subsample_train_indices(train_idx: np.ndarray, train_y: np.ndarray, fraction: float, seed: int = 42) -> np.ndarray:
    """Stratified train-index subsampler for Probe 4 ({0.25, 0.50, 1.00})."""
    if fraction >= 1.0:
        return np.sort(train_idx)
    if not (0.0 < fraction < 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    from sklearn.model_selection import train_test_split

    sub_idx, _ = train_test_split(
        train_idx,
        train_size=fraction,
        stratify=train_y[train_idx],
        random_state=seed,
    )
    return np.sort(sub_idx)
