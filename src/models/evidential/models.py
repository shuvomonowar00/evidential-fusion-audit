"""Audited Evidential Models: TMC (A1), ETMC (A2), RCML (A4), DBF (A8), TMUR (A14)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.evidential.common import (
    EvidentialConfig,
    EvidentialPrediction,
    EvidenceMLPHead,
    dempster_combine_all,
    edl_digamma_loss,
    get_dc_loss,
)

# Published TMUR (beta, gamma) coefficients from _ref_repos/TMUR/src/release/config.py
TMUR_DATASET_COEFFS: dict[str, tuple[float, float]] = {
    "DS1": (0.10, 0.00),   # HandWritten
    "DS2": (0.00, 0.20),   # Scene
    "DS3": (0.05, 0.05),   # Caltech101-6v
    "DS4": (0.05, 0.0001), # LandUse21
    "DS6": (0.05, 0.05),   # CUB
    "DS7": (0.01, 0.02),   # Animal
    "DS8": (0.05, 0.05),   # NUS
}

# Published DBF defaults from _ref_repos/DBF_uncertainty/main.py
DBF_DATASET_PARAMS: dict[str, dict[str, float]] = {
    "DS1": {"lr": 0.003, "annealing": 50, "gamma": 0.7, "weight_decay": 1e-5},
    "DS2": {"lr": 0.01, "annealing": 30, "gamma": 0.5, "weight_decay": 1e-5},
    "DS3": {"lr": 0.0003, "annealing": 30, "gamma": 0.5, "weight_decay": 1e-4},
    "DS6": {"lr": 0.003, "annealing": 10, "gamma": 1.0, "weight_decay": 1e-4},
}


class TMCNet(nn.Module):
    """TMC (Han et al., ICLR 2021): per-view Softplus evidence + reduced Dempster fusion."""

    def __init__(self, view_dims: list[int], num_classes: int, cfg: EvidentialConfig) -> None:
        super().__init__()
        self.num_views = len(view_dims)
        self.num_classes = int(num_classes)
        self.cfg = cfg
        self.heads = nn.ModuleList(
            [
                EvidenceMLPHead(
                    d,
                    self.num_classes,
                    hidden_layers=cfg.hidden_layers,
                    hidden_width=cfg.hidden_width,
                    dropout=cfg.dropout,
                )
                for d in view_dims
            ]
        )

    def forward_opinions(self, views: list[torch.Tensor]) -> dict[str, Any]:
        evidences = [head(x) for head, x in zip(self.heads, views)]
        alphas = [ev + 1.0 for ev in evidences]
        fused_alpha = dempster_combine_all(alphas, num_classes=self.num_classes)
        return {"view_evidences": evidences, "view_alphas": alphas, "fused_alpha": fused_alpha}

    def compute_loss(self, views: list[torch.Tensor], targets: torch.Tensor, epoch: int) -> tuple[torch.Tensor, dict[str, Any]]:
        out = self.forward_opinions(views)
        loss = edl_digamma_loss(
            out["fused_alpha"], targets, epoch, self.num_classes, self.cfg.annealing_epochs, kl_weight=self.cfg.lambda_weight
        )
        for alpha_v in out["view_alphas"]:
            loss = loss + edl_digamma_loss(
                alpha_v, targets, epoch, self.num_classes, self.cfg.annealing_epochs, kl_weight=self.cfg.lambda_weight
            )
        return loss, out


class ETMCNet(nn.Module):
    """ETMC (Han et al., TPAMI 2023): TMC + concatenated pseudo-view fused via Dempster's rule."""

    def __init__(self, view_dims: list[int], num_classes: int, cfg: EvidentialConfig) -> None:
        super().__init__()
        self.num_views = len(view_dims)
        self.num_classes = int(num_classes)
        self.cfg = cfg
        self.heads = nn.ModuleList(
            [
                EvidenceMLPHead(
                    d,
                    self.num_classes,
                    hidden_layers=cfg.hidden_layers,
                    hidden_width=cfg.hidden_width,
                    dropout=cfg.dropout,
                )
                for d in view_dims
            ]
        )
        self.pseudo_head = EvidenceMLPHead(
            sum(view_dims),
            self.num_classes,
            hidden_layers=cfg.hidden_layers,
            hidden_width=cfg.hidden_width,
            dropout=cfg.dropout,
        )

    def forward_opinions(self, views: list[torch.Tensor]) -> dict[str, Any]:
        evidences = [head(x) for head, x in zip(self.heads, views)]
        alphas = [ev + 1.0 for ev in evidences]
        pseudo_ev = self.pseudo_head(torch.cat(views, dim=-1))
        pseudo_alpha = pseudo_ev + 1.0
        fused_alpha = dempster_combine_all([*alphas, pseudo_alpha], num_classes=self.num_classes)
        return {
            "view_evidences": evidences,
            "view_alphas": alphas,
            "pseudo_alpha": pseudo_alpha,
            "fused_alpha": fused_alpha,
        }

    def compute_loss(self, views: list[torch.Tensor], targets: torch.Tensor, epoch: int) -> tuple[torch.Tensor, dict[str, Any]]:
        out = self.forward_opinions(views)
        loss = edl_digamma_loss(
            out["fused_alpha"], targets, epoch, self.num_classes, self.cfg.annealing_epochs, kl_weight=self.cfg.lambda_weight
        )
        loss = loss + edl_digamma_loss(
            out["pseudo_alpha"], targets, epoch, self.num_classes, self.cfg.annealing_epochs, kl_weight=self.cfg.lambda_weight
        )
        for alpha_v in out["view_alphas"]:
            loss = loss + edl_digamma_loss(
                alpha_v, targets, epoch, self.num_classes, self.cfg.annealing_epochs, kl_weight=self.cfg.lambda_weight
            )
        return loss, out


class RCMLNet(nn.Module):
    """RCML (Xu et al., AAAI 2024): sequential pairwise averaging + conflictive divergence loss."""

    def __init__(self, view_dims: list[int], num_classes: int, cfg: EvidentialConfig) -> None:
        super().__init__()
        self.num_views = len(view_dims)
        self.num_classes = int(num_classes)
        self.cfg = cfg
        self.heads = nn.ModuleList(
            [
                EvidenceMLPHead(
                    d,
                    self.num_classes,
                    hidden_layers=cfg.hidden_layers,
                    hidden_width=cfg.hidden_width,
                    dropout=cfg.dropout,
                )
                for d in view_dims
            ]
        )

    def forward_opinions(self, views: list[torch.Tensor]) -> dict[str, Any]:
        evidences = [head(x) for head, x in zip(self.heads, views)]
        alphas = [ev + 1.0 for ev in evidences]
        # Exact sequential pairwise averaging from _ref_repos/RCML/model.py lines 17-19
        fused_ev = evidences[0]
        for i in range(1, self.num_views):
            fused_ev = 0.5 * (evidences[i] + fused_ev)
        return {"view_evidences": evidences, "view_alphas": alphas, "fused_alpha": fused_ev + 1.0}

    def compute_loss(self, views: list[torch.Tensor], targets: torch.Tensor, epoch: int) -> tuple[torch.Tensor, dict[str, Any]]:
        out = self.forward_opinions(views)
        loss_acc = edl_digamma_loss(
            out["fused_alpha"], targets, epoch, self.num_classes, self.cfg.annealing_epochs, kl_weight=1.0
        )
        for alpha_v in out["view_alphas"]:
            loss_acc = loss_acc + edl_digamma_loss(
                alpha_v, targets, epoch, self.num_classes, self.cfg.annealing_epochs, kl_weight=1.0
            )
        loss_acc = loss_acc / float(self.num_views + 1)
        loss = loss_acc + self.cfg.lambda_weight * get_dc_loss(out["view_evidences"])
        return loss, out


class DBFNet(nn.Module):
    """DBF (Bezirganyan et al., AISTATS 2025): conflict-discounted belief fusion prior to averaging."""

    def __init__(self, view_dims: list[int], num_classes: int, cfg: EvidentialConfig) -> None:
        super().__init__()
        self.num_views = len(view_dims)
        self.num_classes = int(num_classes)
        self.cfg = cfg
        self.flambda = float(cfg.dbf_flambda)
        self.heads = nn.ModuleList(
            [
                EvidenceMLPHead(
                    d,
                    self.num_classes,
                    hidden_layers=cfg.hidden_layers,
                    hidden_width=cfg.hidden_width,
                    dropout=cfg.dropout,
                )
                for d in view_dims
            ]
        )

    def forward_opinions(self, views: list[torch.Tensor]) -> dict[str, Any]:
        evidences = [head(x) for head, x in zip(self.heads, views)]
        alphas = [ev + 1.0 for ev in evidences]

        # Exact get_doc_belief_fusion from _ref_repos/DBF_uncertainty/model.py lines 57-77
        ev_tensor = torch.stack(evidences, dim=1)  # (B, V, K)
        strengths = (ev_tensor + 1.0).sum(dim=-1, keepdim=True)
        belief = ev_tensor / strengths
        probs = (ev_tensor + 1.0) / strengths
        unc = float(self.num_classes) / strengths  # (B, V, 1)

        discounts = []
        for i in range(self.num_views):
            cp = torch.abs(probs[:, i : i + 1, :] - probs).sum(dim=-1) / 2.0
            cc = ((1.0 - unc[:, i : i + 1, :]) * (1.0 - unc)).squeeze(-1)
            dc = cp * cc
            agreement = torch.prod((1.0 - (dc + 1e-6).clamp(max=1.0 - 1e-6) ** self.flambda) ** (1.0 / self.flambda), dim=1)
            discounts.append(agreement)

        disc_col = torch.stack(discounts, dim=1).unsqueeze(-1)
        belief_disc = belief * disc_col
        unc_disc = unc * disc_col + 1.0 - disc_col
        ev_disc = float(self.num_classes) * belief_disc / (unc_disc + 1e-6)
        combined_ev = ev_disc.mean(dim=1)
        return {"view_evidences": evidences, "view_alphas": alphas, "fused_alpha": combined_ev + 1.0}

    def compute_loss(self, views: list[torch.Tensor], targets: torch.Tensor, epoch: int) -> tuple[torch.Tensor, dict[str, Any]]:
        out = self.forward_opinions(views)
        loss_acc = edl_digamma_loss(
            out["fused_alpha"], targets, epoch, self.num_classes, self.cfg.annealing_epochs, kl_weight=1.0
        )
        for alpha_v in out["view_alphas"]:
            loss_acc = loss_acc + edl_digamma_loss(
                alpha_v, targets, epoch, self.num_classes, self.cfg.annealing_epochs, kl_weight=1.0
            )
        loss_acc = loss_acc / float(self.num_views + 1)
        loss = loss_acc + self.cfg.lambda_weight * get_dc_loss(out["view_evidences"])
        return loss, out


class _TMURExpert(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(x)
        evidence = F.softplus(self.classifier(hidden))
        return evidence, hidden


class _TMURCrossViewAttention(nn.Module):
    def __init__(self, unified_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = unified_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(unified_dim, unified_dim)
        self.k_proj = nn.Linear(unified_dim, unified_dim)
        self.v_proj = nn.Linear(unified_dim, unified_dim)
        self.out_proj = nn.Linear(unified_dim, unified_dim)
        self.layer_norm = nn.LayerNorm(unified_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_view: torch.Tensor, all_views: torch.Tensor) -> torch.Tensor:
        b, v_cnt, u_dim = all_views.shape
        q = self.q_proj(query_view.unsqueeze(1)).view(b, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(all_views).view(b, v_cnt, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(all_views).view(b, v_cnt, self.num_heads, self.head_dim).transpose(1, 2)
        attn = self.dropout(F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, u_dim)
        return self.layer_norm(query_view + self.out_proj(out))


class TMURNet(nn.Module):
    """TMUR (Zhang et al., ACM MM 2026): private + collaborative experts with unified routing."""

    def __init__(self, view_dims: list[int], num_classes: int, cfg: EvidentialConfig) -> None:
        super().__init__()
        self.num_views = len(view_dims)
        self.num_classes = int(num_classes)
        self.num_experts = self.num_views + 1
        self.cfg = cfg
        self.router_temperature = float(cfg.tmur_router_temp_end)

        u_dim = 256 if cfg.arm == "authors_defaults" else int(cfg.hidden_width)
        exp_h = 512 if cfg.arm == "authors_defaults" else int(cfg.hidden_width)
        rtr_h = 256 if cfg.arm == "authors_defaults" else int(cfg.hidden_width)
        n_heads = int(cfg.tmur_num_heads) if (u_dim % int(cfg.tmur_num_heads) == 0) else 2

        self.view_projections = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, u_dim), nn.LayerNorm(u_dim)) for d in view_dims]
        )
        self.cross_attention = _TMURCrossViewAttention(u_dim, n_heads, cfg.dropout)
        self.router = nn.Sequential(
            nn.Linear(u_dim * self.num_views, rtr_h),
            nn.ReLU(),
            nn.Linear(rtr_h, self.num_experts),
        )
        self.experts = nn.ModuleList(
            [_TMURExpert(u_dim, exp_h, self.num_classes, cfg.dropout) for _ in range(self.num_views)]
            + [_TMURExpert(u_dim * self.num_views, exp_h, self.num_classes, cfg.dropout)]
        )

    def forward_opinions(self, views: list[torch.Tensor]) -> dict[str, Any]:
        proj = [p(x) for p, x in zip(self.view_projections, views)]
        stacked = torch.stack(proj, dim=1)
        router_views = [self.cross_attention(proj[i], stacked) for i in range(self.num_views)]
        router_in = torch.cat(router_views, dim=1)
        logits = self.router(router_in)
        if self.training and self.cfg.tmur_router_noise_std > 0.0:
            logits = logits + torch.randn_like(logits) * self.cfg.tmur_router_noise_std
        gate_weights = F.softmax(logits / max(self.router_temperature, 1e-6), dim=-1)

        expert_inputs = [*proj, torch.cat(proj, dim=1)]
        expert_evidences, expert_alphas, expert_hidden = [], [], []
        for expert, ex_in in zip(self.experts, expert_inputs):
            ev, hid = expert(ex_in)
            expert_evidences.append(ev)
            expert_alphas.append(ev + 1.0)
            expert_hidden.append(hid)

        ev_stack = torch.stack(expert_evidences, dim=1)
        fused_ev = torch.sum(ev_stack * gate_weights.unsqueeze(-1), dim=1)
        return {
            "view_evidences": expert_evidences[: self.num_views],
            "view_alphas": expert_alphas[: self.num_views],
            "expert_alphas": expert_alphas,
            "expert_hidden": expert_hidden,
            "gate_weights": gate_weights,
            "fused_alpha": fused_ev + 1.0,
        }

    def compute_loss(self, views: list[torch.Tensor], targets: torch.Tensor, epoch: int) -> tuple[torch.Tensor, dict[str, Any]]:
        out = self.forward_opinions(views)
        fused_loss = edl_digamma_loss(
            out["fused_alpha"], targets, epoch, self.num_classes, self.cfg.annealing_epochs, kl_weight=self.cfg.kl_weight
        )
        aux_loss = torch.stack(
            [
                edl_digamma_loss(a, targets, epoch, self.num_classes, self.cfg.annealing_epochs, kl_weight=self.cfg.kl_weight)
                for a in out["expert_alphas"]
            ]
        ).mean()

        avg_usage = out["gate_weights"].mean(dim=0)
        balance_loss = torch.clamp(avg_usage.square().sum() - 1.5 / float(self.num_experts), min=0.0)

        priv = out["expert_hidden"][: self.num_views]
        normed = [F.normalize(h, p=2, dim=1) for h in priv]
        pair_div = []
        for i in range(len(normed)):
            for j in range(i + 1, len(normed)):
                pair_div.append((normed[i] * normed[j]).sum(dim=1).square().mean())
        div_loss = torch.stack(pair_div).mean() if pair_div else fused_loss.new_zeros(())

        alpha_w = float(self.cfg.lambda_weight)
        total = fused_loss + alpha_w * aux_loss + float(self.cfg.tmur_beta) * balance_loss + float(self.cfg.tmur_gamma) * div_loss
        return total, out


def get_authors_default_config(method: str, dataset_id: str) -> EvidentialConfig:
    """Return exact repo-default hyperparameters verified in _ref_repos/."""
    m = method.upper()
    if m == "TMC":
        return EvidentialConfig(
            arm="authors_defaults", hidden_layers=0, dropout=0.0, lr=3e-4, weight_decay=1e-5,
            max_epochs=500, batch_size=200, patience=0, annealing_epochs=50, lambda_weight=1.0,
        )
    if m == "ETMC":
        return EvidentialConfig(
            arm="authors_defaults", hidden_layers=1, hidden_width=128, dropout=0.1, lr=1e-4, weight_decay=1e-5,
            max_epochs=500, batch_size=200, patience=20, annealing_epochs=10, lambda_weight=1.0,
        )
    if m == "RCML":
        return EvidentialConfig(
            arm="authors_defaults", hidden_layers=0, dropout=0.1, lr=3e-3, weight_decay=1e-5,
            max_epochs=500, batch_size=200, patience=0, annealing_epochs=50, lambda_weight=1.0,
        )
    if m == "DBF":
        p = DBF_DATASET_PARAMS.get(dataset_id, {"lr": 0.003, "annealing": 50, "gamma": 1.0, "weight_decay": 1e-5})
        return EvidentialConfig(
            arm="authors_defaults", hidden_layers=0, dropout=0.1, lr=float(p["lr"]), weight_decay=float(p["weight_decay"]),
            max_epochs=500, batch_size=200, patience=0, annealing_epochs=int(p["annealing"]),
            lambda_weight=float(p["gamma"]), dbf_flambda=1.0,
        )
    if m == "TMUR":
        beta, gamma = TMUR_DATASET_COEFFS.get(dataset_id, (0.05, 0.05))
        return EvidentialConfig(
            arm="authors_defaults", hidden_layers=1, hidden_width=256, dropout=0.1, lr=1e-3, weight_decay=1e-5,
            max_epochs=300, batch_size=128, patience=40, annealing_epochs=50,
            lambda_weight=0.3, kl_weight=0.0, tmur_beta=beta, tmur_gamma=gamma,
        )
    raise ValueError(f"Unknown evidential method: {method!r}")


_MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "TMC": TMCNet,
    "ETMC": ETMCNet,
    "RCML": RCMLNet,
    "DBF": DBFNet,
    "TMUR": TMURNet,
}


class EvidentialTrainer:
    """Unified fit/predict trainer for TMC, ETMC, RCML, DBF, and TMUR."""

    def __init__(
        self,
        method: str,
        num_classes: int,
        cfg: EvidentialConfig,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        self.method = method.upper()
        if self.method not in _MODEL_CLASSES:
            raise ValueError(f"Unsupported evidential method {method!r}")
        self.num_classes = int(num_classes)
        self.cfg = cfg
        self.seed = int(seed)
        self.device = device
        self.net: nn.Module | None = None
        self.history: dict[str, list[float]] = {}

    def fit(
        self,
        train_views: list[np.ndarray],
        train_y: np.ndarray,
        val_tune_views: list[np.ndarray],
        val_tune_y: np.ndarray,
    ) -> "EvidentialTrainer":
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        gen = torch.Generator().manual_seed(self.seed)

        view_dims = [int(v.shape[1]) for v in train_views]
        self.net = _MODEL_CLASSES[self.method](view_dims, self.num_classes, self.cfg).to(self.device)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

        scheduler = None
        if self.method == "TMUR":
            warmup = int(self.cfg.tmur_warmup_epochs)
            total_ep = int(self.cfg.max_epochs)

            def _lr_lambda(curr_ep: int) -> float:
                ep = curr_ep + 1
                if warmup > 0 and ep <= warmup:
                    return float(ep) / float(warmup)
                rem = max(1, total_ep - warmup)
                prog = min(max(float(ep - warmup) / float(rem), 0.0), 1.0)
                return 0.5 * (1.0 + math.cos(math.pi * prog))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        n_train = int(train_y.shape[0])
        train_x_t = [torch.tensor(v, dtype=torch.float32, device=self.device) for v in train_views]
        train_y_t = torch.tensor(train_y, dtype=torch.long, device=self.device)

        val_tensors = [torch.tensor(v, dtype=torch.float32, device=self.device) for v in val_tune_views]
        val_y_np = np.asarray(val_tune_y, dtype=np.int64)

        best_val_nll = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        stale = 0
        val_nlls: list[float] = []

        for epoch in range(1, self.cfg.max_epochs + 1):
            if self.method == "TMUR":
                ann_ep = max(1, int(round(self.cfg.max_epochs * self.cfg.tmur_router_temp_ratio)))
                if epoch - 1 >= ann_ep:
                    temp = self.cfg.tmur_router_temp_end
                else:
                    prog = float(epoch - 1) / float(max(1, ann_ep - 1))
                    temp = self.cfg.tmur_router_temp_start + (self.cfg.tmur_router_temp_end - self.cfg.tmur_router_temp_start) * prog
                self.net.router_temperature = max(float(temp), 1e-6)

            self.net.train()
            perm = torch.randperm(n_train, generator=gen).to(self.device)
            for start in range(0, n_train, self.cfg.batch_size):
                idx = perm[start : start + self.cfg.batch_size]
                bx = [t[idx] for t in train_x_t]
                by = train_y_t[idx]
                optimizer.zero_grad()
                loss, _ = self.net.compute_loss(bx, by, epoch)
                loss.backward()
                optimizer.step()

            if scheduler is not None:
                scheduler.step()

            self.net.eval()
            with torch.no_grad():
                v_out = self.net.forward_opinions(val_tensors)
                fa = v_out["fused_alpha"]
                probs = (fa / fa.sum(dim=1, keepdim=True)).cpu().numpy()
                p_true = np.clip(probs[np.arange(len(val_y_np)), val_y_np], 1e-12, 1.0)
                val_nll = float(-np.mean(np.log(p_true)))
            val_nlls.append(val_nll)

            if self.cfg.patience > 0:
                if val_nll < best_val_nll - 1e-6:
                    best_val_nll = val_nll
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.cfg.patience:
                        break

        if self.cfg.patience > 0:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.net.eval()
        del train_x_t, train_y_t, val_tensors
        self.history = {"val_nll": val_nlls, "best_val_nll": [min(val_nlls) if val_nlls else float("nan")]}
        return self

    @torch.no_grad()
    def predict(self, views: list[np.ndarray], batch_size: int = 1024) -> EvidentialPrediction:
        if self.net is None:
            raise RuntimeError("EvidentialTrainer must be fitted before predict()")
        self.net.eval()
        n = int(views[0].shape[0])
        fused_chunks: list[np.ndarray] = []
        view_chunks: list[list[np.ndarray]] = [[] for _ in views]
        pseudo_chunks: list[np.ndarray] = []

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            bx = [torch.tensor(v[start:end], dtype=torch.float32, device=self.device) for v in views]
            out = self.net.forward_opinions(bx)
            fused_chunks.append(out["fused_alpha"].cpu().numpy())
            for idx, va in enumerate(out["view_alphas"]):
                view_chunks[idx].append(va.cpu().numpy())
            if "pseudo_alpha" in out:
                pseudo_chunks.append(out["pseudo_alpha"].cpu().numpy())

        fused_alpha = np.concatenate(fused_chunks, axis=0)
        s_a = np.sum(fused_alpha, axis=1, keepdims=True)
        probs = fused_alpha / s_a
        vacuity = (float(self.num_classes) / s_a).reshape(-1)

        view_alphas = [np.concatenate(chunks, axis=0) for chunks in view_chunks]
        view_strengths = [np.sum(a, axis=1) for a in view_alphas]
        view_beliefs = [np.maximum(a - 1.0, 0.0) / s.reshape(-1, 1) for a, s in zip(view_alphas, view_strengths)]
        view_vacuities = [float(self.num_classes) / s for s in view_strengths]

        return EvidentialPrediction(
            probs=probs,
            y_pred=np.argmax(probs, axis=1),
            uncertainty=vacuity,
            fused_alpha=fused_alpha,
            view_alphas=view_alphas,
            view_beliefs=view_beliefs,
            view_vacuities=view_vacuities,
            view_strengths=view_strengths,
            pseudo_alpha=np.concatenate(pseudo_chunks, axis=0) if pseudo_chunks else None,
        )

    def n_parameters(self) -> int:
        if self.net is None:
            return 0
        return int(sum(p.numel() for p in self.net.parameters()))
