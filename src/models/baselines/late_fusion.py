"""Trained non-evidential baselines: B1, B1-PV (post-hoc), B2-Concat, B2-MCD, and B3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.models.baselines.mlp_backbone import (
    MLPConfig,
    TabularMLP,
    fit_per_view_temperatures,
    fit_shared_temperature,
    predict_logits,
    predictive_entropy,
    softmax_np,
    train_classifier_mlp,
)


@dataclass
class LateFusionOutput:
    """Standardized prediction bundle returned by non-evidential baselines."""

    probs: np.ndarray
    y_pred: np.ndarray
    uncertainty: np.ndarray
    view_probs: list[np.ndarray] | None = None
    view_logits: list[np.ndarray] | None = None
    mutual_information: np.ndarray | None = None


class B1LateFusion:
    """B1: Per-view MLPs trained with independent CE losses + shared temperature T on val_tune."""

    def __init__(self, n_classes: int, cfg: MLPConfig | None = None, seed: int = 0, device: str = "cpu") -> None:
        self.n_classes = int(n_classes)
        self.cfg = cfg or MLPConfig()
        self.seed = int(seed)
        self.device = device
        self.view_models: list[TabularMLP] = []
        self.shared_temperature: float = 1.0
        self.per_view_temperatures: list[float] = []
        self.history: list[dict[str, list[float]]] = []

    def fit(
        self,
        train_views: list[np.ndarray],
        train_y: np.ndarray,
        val_tune_views: list[np.ndarray],
        val_tune_y: np.ndarray,
    ) -> "B1LateFusion":
        self.view_models = []
        self.history = []
        val_logits: list[np.ndarray] = []

        for v_idx, (x_tr, x_va) in enumerate(zip(train_views, val_tune_views)):
            model, hist = train_classifier_mlp(
                x_tr,
                train_y,
                x_va,
                val_tune_y,
                n_classes=self.n_classes,
                cfg=self.cfg,
                seed=self.seed * 100 + v_idx,
                device=self.device,
            )
            self.view_models.append(model)
            self.history.append(hist)
            val_logits.append(predict_logits(model, x_va, device=self.device))

        self.shared_temperature = fit_shared_temperature(val_logits, val_tune_y)
        self.per_view_temperatures = fit_per_view_temperatures(val_logits, val_tune_y)
        return self

    def predict_logits_by_view(self, views: list[np.ndarray]) -> list[np.ndarray]:
        return [predict_logits(m, x, device=self.device) for m, x in zip(self.view_models, views)]

    def predict(self, views: list[np.ndarray], per_view_temp: bool = False) -> LateFusionOutput:
        logits_by_view = self.predict_logits_by_view(views)
        if per_view_temp:
            view_probs = [softmax_np(z, t) for z, t in zip(logits_by_view, self.per_view_temperatures)]
        else:
            view_probs = [softmax_np(z, self.shared_temperature) for z in logits_by_view]
        fused = np.mean(view_probs, axis=0)
        return LateFusionOutput(
            probs=fused,
            y_pred=np.argmax(fused, axis=1),
            uncertainty=predictive_entropy(fused),
            view_probs=view_probs,
            view_logits=logits_by_view,
        )

    def n_parameters(self) -> int:
        return int(sum(p.numel() for m in self.view_models for p in m.parameters()))


class B2ConcatMLP:
    """B2-Concat: Early concatenation of all views into one MLP + validation temperature T."""

    def __init__(self, n_classes: int, cfg: MLPConfig | None = None, seed: int = 0, device: str = "cpu") -> None:
        self.n_classes = int(n_classes)
        self.cfg = cfg or MLPConfig()
        self.seed = int(seed)
        self.device = device
        self.model: TabularMLP | None = None
        self.temperature: float = 1.0
        self.history: dict[str, list[float]] = {}

    @staticmethod
    def _concat(views: list[np.ndarray]) -> np.ndarray:
        return np.concatenate([np.asarray(v, dtype=np.float32) for v in views], axis=1)

    def fit(
        self,
        train_views: list[np.ndarray],
        train_y: np.ndarray,
        val_tune_views: list[np.ndarray],
        val_tune_y: np.ndarray,
    ) -> "B2ConcatMLP":
        x_tr = self._concat(train_views)
        x_va = self._concat(val_tune_views)
        self.model, self.history = train_classifier_mlp(
            x_tr,
            train_y,
            x_va,
            val_tune_y,
            n_classes=self.n_classes,
            cfg=self.cfg,
            seed=self.seed,
            device=self.device,
        )
        val_logits = predict_logits(self.model, x_va, device=self.device)
        self.temperature = fit_shared_temperature([val_logits], val_tune_y)
        return self

    def predict(self, views: list[np.ndarray]) -> LateFusionOutput:
        if self.model is None:
            raise RuntimeError("B2ConcatMLP must be fitted before calling predict()")
        logits = predict_logits(self.model, self._concat(views), device=self.device)
        probs = softmax_np(logits, self.temperature)
        return LateFusionOutput(
            probs=probs,
            y_pred=np.argmax(probs, axis=1),
            uncertainty=predictive_entropy(probs),
        )

    def n_parameters(self) -> int:
        if self.model is None:
            return 0
        return int(sum(p.numel() for p in self.model.parameters()))


class B2MCDropout:
    """B2-MCD: Per-view MLPs with non-zero dropout evaluated via S=30 stochastic passes."""

    def __init__(
        self,
        n_classes: int,
        cfg: MLPConfig | None = None,
        n_passes: int = 30,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        cfg_obj = cfg or MLPConfig(dropout=0.2)
        if cfg_obj.dropout <= 0.0:
            raise ValueError("B2-MCD requires strictly positive dropout (in {0.1, 0.2, 0.5})")
        self.n_classes = int(n_classes)
        self.cfg = cfg_obj
        self.n_passes = int(n_passes)
        self.seed = int(seed)
        self.device = device
        self.view_models: list[TabularMLP] = []

    def fit(
        self,
        train_views: list[np.ndarray],
        train_y: np.ndarray,
        val_tune_views: list[np.ndarray],
        val_tune_y: np.ndarray,
    ) -> "B2MCDropout":
        self.view_models = []
        for v_idx, (x_tr, x_va) in enumerate(zip(train_views, val_tune_views)):
            model, _ = train_classifier_mlp(
                x_tr,
                train_y,
                x_va,
                val_tune_y,
                n_classes=self.n_classes,
                cfg=self.cfg,
                seed=self.seed * 100 + v_idx,
                device=self.device,
            )
            self.view_models.append(model)
        return self

    @torch.no_grad()
    def predict(self, views: list[np.ndarray]) -> LateFusionOutput:
        torch.manual_seed(self.seed + 5000)
        pass_fused_probs: list[np.ndarray] = []
        view_tensors = [torch.tensor(v, dtype=torch.float32, device=self.device) for v in views]

        for m in self.view_models:
            m.eval()
            for mod in m.modules():
                if isinstance(mod, nn.Dropout):
                    mod.train()

        for _ in range(self.n_passes):
            view_probs = []
            for m, x_t in zip(self.view_models, view_tensors):
                logits = m(x_t).cpu().numpy()
                view_probs.append(softmax_np(logits, temperature=1.0))
            pass_fused_probs.append(np.mean(view_probs, axis=0))

        for m in self.view_models:
            m.eval()

        pass_stack = np.stack(pass_fused_probs, axis=0)  # (S, N, K)
        mean_probs = np.mean(pass_stack, axis=0)
        total_ent = predictive_entropy(mean_probs)
        expected_ent = np.mean([predictive_entropy(p) for p in pass_stack], axis=0)
        mi = np.maximum(0.0, total_ent - expected_ent)
        return LateFusionOutput(
            probs=mean_probs,
            y_pred=np.argmax(mean_probs, axis=1),
            uncertainty=total_ent,
            mutual_information=mi,
        )


class B3DeepEnsemble:
    """B3: M=5 Deep Ensemble reusing B1's tuned configuration across distinct seeds."""

    def __init__(
        self,
        n_classes: int,
        cfg: MLPConfig | None = None,
        n_members: int = 5,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        self.n_classes = int(n_classes)
        self.cfg = cfg or MLPConfig()
        self.n_members = int(n_members)
        self.seed = int(seed)
        self.device = device
        self.members: list[B1LateFusion] = []

    def fit(
        self,
        train_views: list[np.ndarray],
        train_y: np.ndarray,
        val_tune_views: list[np.ndarray],
        val_tune_y: np.ndarray,
    ) -> "B3DeepEnsemble":
        self.members = []
        for m_idx in range(self.n_members):
            member_seed = self.seed * 1000 + m_idx + 10
            member = B1LateFusion(self.n_classes, cfg=self.cfg, seed=member_seed, device=self.device)
            member.fit(train_views, train_y, val_tune_views, val_tune_y)
            self.members.append(member)
        return self

    def predict(self, views: list[np.ndarray]) -> LateFusionOutput:
        member_outs = [m.predict(views, per_view_temp=False) for m in self.members]
        member_probs = np.stack([o.probs for o in member_outs], axis=0)  # (M, N, K)
        mean_probs = np.mean(member_probs, axis=0)
        total_ent = predictive_entropy(mean_probs)
        expected_ent = np.mean([predictive_entropy(p) for p in member_probs], axis=0)
        mi = np.maximum(0.0, total_ent - expected_ent)
        return LateFusionOutput(
            probs=mean_probs,
            y_pred=np.argmax(mean_probs, axis=1),
            uncertainty=total_ent,
            mutual_information=mi,
        )

    def n_parameters(self) -> int:
        return int(sum(m.n_parameters() for m in self.members))
