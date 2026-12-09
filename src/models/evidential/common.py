"""Shared Subjective Logic operators, EDL losses, and tabular evidence heads."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class EvidentialConfig:
    """Unified configuration supporting both equal-budget and authors-defaults arms."""

    arm: str = "equal_budget"            # "equal_budget" | "authors_defaults"
    hidden_layers: int = 2               # 0 = linear classifier (TMC/RCML default), 1 or 2 for equal-budget MLP
    hidden_width: int = 128
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 200
    batch_size: int = 128
    patience: int = 20                   # <= 0 disables early stopping (fixed epochs)
    annealing_epochs: int = 50
    lambda_weight: float = 1.0           # kl_weight for TMC/ETMC; gamma for RCML/DBF; alpha for TMUR
    kl_weight: float = 1.0               # TMUR edl_kl_weight (0.0 in TMUR defaults)
    dbf_flambda: float = 1.0
    tmur_beta: float = 0.05
    tmur_gamma: float = 0.05
    tmur_num_heads: int = 4
    tmur_warmup_epochs: int = 10
    tmur_router_temp_start: float = 3.0
    tmur_router_temp_end: float = 1.0
    tmur_router_temp_ratio: float = 0.6
    tmur_router_noise_std: float = 0.1


@dataclass
class EvidentialPrediction:
    """Standardized output bundle across all 5 evidential models."""

    probs: np.ndarray                     # (N, K) projected Dirichlet mean p = alpha / S
    y_pred: np.ndarray                    # (N,) argmax(probs)
    uncertainty: np.ndarray               # (N,) fused vacuity u = K / S_a
    fused_alpha: np.ndarray               # (N, K)
    view_alphas: list[np.ndarray]         # len V, each (N, K)
    view_beliefs: list[np.ndarray]        # len V, each (N, K)
    view_vacuities: list[np.ndarray]      # len V, each (N,)
    view_strengths: list[np.ndarray]      # len V, each (N,)
    pseudo_alpha: np.ndarray | None = None


class EvidenceMLPHead(nn.Module):
    """Per-view tabular MLP (or linear head when hidden_layers=0) with Softplus evidence."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden_layers: int = 2,
        hidden_width: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        curr = int(in_dim)
        for _ in range(int(hidden_layers)):
            layers.append(nn.Linear(curr, hidden_width))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            curr = hidden_width
        layers.append(nn.Linear(curr, num_classes))
        layers.append(nn.Softplus())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def kl_divergence(alpha: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Device-safe Dirichlet KL(Dir(alpha) || Dir(1)) matching Han-Zongbo/TMC & RCML."""
    beta = torch.ones((1, num_classes), dtype=alpha.dtype, device=alpha.device)
    s_alpha = torch.sum(alpha, dim=1, keepdim=True)
    s_beta = torch.sum(beta, dim=1, keepdim=True)
    ln_b = torch.lgamma(s_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
    ln_b_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(s_beta)
    dg0 = torch.digamma(s_alpha)
    dg1 = torch.digamma(alpha)
    return torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + ln_b + ln_b_uni


def edl_digamma_loss(
    alpha: torch.Tensor,
    targets: torch.Tensor,
    epoch: int,
    num_classes: int,
    annealing_epochs: int,
    kl_weight: float = 1.0,
) -> torch.Tensor:
    """Evidential digamma cross-entropy + annealed Dirichlet KL penalty."""
    one_hot = F.one_hot(targets, num_classes=num_classes).to(dtype=alpha.dtype)
    s = torch.sum(alpha, dim=1, keepdim=True)
    fit = torch.sum(one_hot * (torch.digamma(s) - torch.digamma(alpha)), dim=1, keepdim=True)
    if kl_weight <= 0.0:
        return torch.mean(fit)
    annealing_coef = min(1.0, float(epoch) / float(max(1, annealing_epochs)))
    kl_alpha = (alpha - 1.0) * (1.0 - one_hot) + 1.0
    reg = annealing_coef * float(kl_weight) * kl_divergence(kl_alpha, num_classes)
    return torch.mean(fit + reg)


def get_dc_loss(evidences: list[torch.Tensor]) -> torch.Tensor:
    """RCML / DBF degree-of-conflict regularization across view pairs."""
    num_views = len(evidences)
    if num_views < 2:
        return evidences[0].new_zeros(())
    num_classes = evidences[0].shape[1]
    probs_list = []
    unc_list = []
    for ev in evidences:
        alpha = ev + 1.0
        s = torch.sum(alpha, dim=1, keepdim=True)
        probs_list.append(alpha / s)
        unc_list.append((float(num_classes) / s).squeeze(1))

    p = torch.stack(probs_list, dim=0)  # (V, B, K)
    u = torch.stack(unc_list, dim=0)    # (V, B)
    dc_sum = evidences[0].new_zeros((evidences[0].shape[0],))
    for i in range(num_views):
        pd = torch.sum(torch.abs(p - p[i]) / 2.0, dim=2) / float(num_views - 1)
        cc = (1.0 - u[i]) * (1.0 - u)
        dc_sum = dc_sum + torch.sum(pd * cc, dim=0)
    return torch.mean(dc_sum)


def dempster_combine_two(
    alpha1: torch.Tensor,
    alpha2: torch.Tensor,
    num_classes: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Reduced Dempster combination rule from Han-Zongbo/TMC with safe denominator."""
    s1 = torch.sum(alpha1, dim=1, keepdim=True)
    s2 = torch.sum(alpha2, dim=1, keepdim=True)
    b1 = (alpha1 - 1.0) / s1
    b2 = (alpha2 - 1.0) / s2
    u1 = float(num_classes) / s1
    u2 = float(num_classes) / s2

    bb = torch.bmm(b1.unsqueeze(2), b2.unsqueeze(1))
    bb_sum = torch.sum(bb, dim=(1, 2))
    bb_diag = torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)
    conflict_c = (bb_sum - bb_diag).clamp(min=0.0, max=1.0 - eps)
    denom = (1.0 - conflict_c).unsqueeze(1)

    b_a = (b1 * b2 + b1 * u2 + b2 * u1) / denom
    u_a = (u1 * u2) / denom
    s_a = float(num_classes) / u_a.clamp_min(eps)
    e_a = b_a * s_a
    return e_a + 1.0


def dempster_combine_all(alphas: list[torch.Tensor], num_classes: int) -> torch.Tensor:
    """Sequential reduced Dempster combination across V views."""
    alpha_a = alphas[0]
    for v in range(1, len(alphas)):
        alpha_a = dempster_combine_two(alpha_a, alphas[v], num_classes=num_classes)
    return alpha_a
