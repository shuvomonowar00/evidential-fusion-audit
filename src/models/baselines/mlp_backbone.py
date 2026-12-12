"""Shared tabular MLP backbone, deterministic trainer, and validation temperature scaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.models.baselines.posthoc import (
    fit_per_view_temperatures,
    fit_shared_temperature,
    predictive_entropy,
    softmax_np,
)


@dataclass(frozen=True)
class MLPConfig:
    """Hyperparameter configuration within the unified equal-budget search space."""

    hidden_layers: int = 2
    hidden_width: int = 128
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 200
    batch_size: int = 128
    patience: int = 20


class TabularMLP(nn.Module):
    """1- or 2-hidden-layer ReLU+Dropout MLP mapping view features to class logits."""

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        hidden_layers: int = 2,
        hidden_width: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if hidden_layers not in {1, 2}:
            raise ValueError(f"hidden_layers must be 1 or 2, got {hidden_layers}")
        layers: list[nn.Module] = []
        curr_dim = in_dim
        for _ in range(hidden_layers):
            layers.append(nn.Linear(curr_dim, hidden_width))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            curr_dim = hidden_width
        layers.append(nn.Linear(curr_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_classifier_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    cfg: MLPConfig,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[TabularMLP, dict[str, list[float]]]:
    """Train a TabularMLP with Adam and early stopping on val_tune NLL."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    gen = torch.Generator().manual_seed(seed)

    model = TabularMLP(
        in_dim=int(x_train.shape[1]),
        n_classes=n_classes,
        hidden_layers=cfg.hidden_layers,
        hidden_width=cfg.hidden_width,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()

    n_train = int(y_train.shape[0])
    x_tr_t = torch.tensor(x_train, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_train, dtype=torch.long, device=device)

    x_va_t = torch.tensor(x_val, dtype=torch.float32, device=device)
    y_va_t = torch.tensor(y_val, dtype=torch.long, device=device)

    best_val_nll = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale_epochs = 0
    train_losses: list[float] = []
    val_losses: list[float] = []

    for _ in range(cfg.max_epochs):
        model.train()
        batch_losses: list[float] = []
        perm = torch.randperm(n_train, generator=gen).to(device)
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            optimizer.zero_grad()
            loss = criterion(model(x_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(x_va_t), y_va_t).item())

        train_losses.append(float(np.mean(batch_losses)) if batch_losses else val_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_nll - 1e-6:
            best_val_nll = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    del x_tr_t, y_tr_t, x_va_t, y_va_t
    return model, {"train_nll": train_losses, "val_nll": val_losses, "best_val_nll": [best_val_nll]}


@torch.no_grad()
def predict_logits(model: TabularMLP, x: np.ndarray, device: str = "cpu", batch_size: int = 1024) -> np.ndarray:
    """Compute deterministic logits for a 2D numpy feature array."""
    model.eval()
    x_t = torch.tensor(x, dtype=torch.float32)
    outs: list[np.ndarray] = []
    for start in range(0, len(x_t), batch_size):
        batch = x_t[start : start + batch_size].to(device)
        outs.append(model(batch).cpu().numpy())
    return np.concatenate(outs, axis=0)
