"""Liu (2006) 2D conflict verification: <m(empty), difBetP> across all view pairs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Liu2DResult:
    """Per-sample and summary Liu (2006) 2D conflict metrics."""

    m_empty_mean: np.ndarray     # (N,) mean pairwise m(empty)
    m_empty_max: np.ndarray      # (N,) max pairwise m(empty)
    difbetp_mean: np.ndarray     # (N,) mean pairwise difBetP
    difbetp_max: np.ndarray      # (N,) max pairwise difBetP
    n_pairs: int

    def summarize(self, mask: np.ndarray | None = None) -> dict[str, float]:
        idx = np.ones_like(self.m_empty_mean, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if not np.any(idx):
            return {
                "n": 0,
                "m_empty_mean": float("nan"),
                "m_empty_max": float("nan"),
                "difbetp_mean": float("nan"),
                "difbetp_max": float("nan"),
            }
        return {
            "n": int(np.sum(idx)),
            "m_empty_mean": float(np.mean(self.m_empty_mean[idx])),
            "m_empty_max": float(np.mean(self.m_empty_max[idx])),
            "difbetp_mean": float(np.mean(self.difbetp_mean[idx])),
            "difbetp_max": float(np.mean(self.difbetp_max[idx])),
        }


def compute_betp(belief_mass: np.ndarray, vacuity: np.ndarray) -> np.ndarray:
    """Compute pignistic probability BetP(k) = b_k + u / K for Dirichlet-derived masses."""
    b = np.asarray(belief_mass, dtype=np.float64)
    u = np.asarray(vacuity, dtype=np.float64).reshape(-1, 1)
    k = b.shape[1]
    return b + u / float(k)


def compute_liu_2d_conflict(
    belief_masses_by_view: list[np.ndarray],
    vacuities_by_view: list[np.ndarray] | None = None,
) -> Liu2DResult:
    """Compute Liu (2006) <m(empty), difBetP> across all (V choose 2) view pairs.

    For two probability distributions BetP_1, BetP_2 on a finite frame Theta of size K,
    difBetP = max_{A subset Theta} |BetP_1(A) - BetP_2(A)| equals the total variation
    distance 0.5 * sum_k |BetP_1(k) - BetP_2(k)|.
    """
    n_views = len(belief_masses_by_view)
    if n_views < 2:
        raise ValueError("Liu 2D conflict requires at least 2 views")

    b_list = [np.asarray(b, dtype=np.float64) for b in belief_masses_by_view]
    n_samples = b_list[0].shape[0]
    if vacuities_by_view is None:
        u_list = [np.clip(1.0 - np.sum(b, axis=1), 0.0, 1.0) for b in b_list]
    else:
        u_list = [np.asarray(u, dtype=np.float64).reshape(-1) for u in vacuities_by_view]

    betp_list = [compute_betp(b, u) for b, u in zip(b_list, u_list)]

    pair_m_empty: list[np.ndarray] = []
    pair_difbetp: list[np.ndarray] = []
    for i in range(n_views):
        sum_bi = np.sum(b_list[i], axis=1)
        for j in range(i + 1, n_views):
            sum_bj = np.sum(b_list[j], axis=1)
            agree_bb = np.sum(b_list[i] * b_list[j], axis=1)
            m_empty = np.clip(sum_bi * sum_bj - agree_bb, 0.0, 1.0)
            difbetp = 0.5 * np.sum(np.abs(betp_list[i] - betp_list[j]), axis=1)
            pair_m_empty.append(m_empty)
            pair_difbetp.append(difbetp)

    m_stack = np.stack(pair_m_empty, axis=1)
    d_stack = np.stack(pair_difbetp, axis=1)
    return Liu2DResult(
        m_empty_mean=np.mean(m_stack, axis=1),
        m_empty_max=np.max(m_stack, axis=1),
        difbetp_mean=np.mean(d_stack, axis=1),
        difbetp_max=np.max(d_stack, axis=1),
        n_pairs=len(pair_m_empty),
    )
