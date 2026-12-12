"""Test-time view-conflict injection suite (P1-P4) with strict train/val isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ConflictBatch:
    """Output of a test-time conflict protocol applied strictly to test_views."""

    protocol: str
    views: list[np.ndarray]
    is_conflict: np.ndarray        # bool array of shape (N_test,)
    corrupted_view: np.ndarray     # int array of shape (N_test,), -1 if clean
    rate: float
    sigma: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def _validate_test_inputs(test_views: list[np.ndarray], test_y: np.ndarray | None = None) -> tuple[int, int]:
    if not test_views:
        raise ValueError("test_views must be non-empty")
    n = int(test_views[0].shape[0])
    for idx, v in enumerate(test_views):
        if v.ndim != 2 or int(v.shape[0]) != n:
            raise ValueError(f"View {idx} shape {v.shape} inconsistent with N={n}")
    if test_y is not None and int(test_y.shape[0]) != n:
        raise ValueError(f"test_y length {test_y.shape[0]} != N={n}")
    return n, len(test_views)


def _sample_corrupted_indices(n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    if not (0.0 <= rate <= 1.0):
        raise ValueError(f"Corruption rate must be in [0, 1], got {rate}")
    k_corr = int(round(rate * n))
    if k_corr == 0:
        return np.array([], dtype=np.int64)
    return np.sort(rng.choice(n, size=k_corr, replace=False).astype(np.int64))


def inject_p1_fixed_prototype(
    test_views: list[np.ndarray],
    test_y: np.ndarray,
    rate: float,
    seed: int = 42,
) -> ConflictBatch:
    """P1 (RCML artifact): replace random view v* with first test sample of class (y + 1) mod K."""
    n, n_views = _validate_test_inputs(test_views, test_y)
    classes = np.unique(test_y)
    n_classes = int(classes.size)
    if n_classes < 2:
        raise ValueError("P1 requires at least 2 classes in test_y")
    if not np.array_equal(classes, np.arange(n_classes)):
        raise ValueError(f"Expected contiguous 0..{n_classes - 1} labels, got {classes.tolist()}")

    first_idx_by_class: dict[int, int] = {}
    for cls in range(n_classes):
        matches = np.flatnonzero(test_y == cls)
        first_idx_by_class[cls] = int(matches[0])

    rng = np.random.default_rng(seed)
    corr_idx = _sample_corrupted_indices(n, rate, rng)
    out_views = [v.astype(np.float32, copy=True) for v in test_views]
    is_conflict = np.zeros(n, dtype=bool)
    corrupted_view = np.full(n, -1, dtype=np.int64)

    for i in corr_idx:
        v_star = int(rng.integers(0, n_views))
        target_cls = (int(test_y[i]) + 1) % n_classes
        proto_idx = first_idx_by_class[target_cls]
        out_views[v_star][i] = test_views[v_star][proto_idx]
        is_conflict[i] = True
        corrupted_view[i] = v_star

    return ConflictBatch(
        protocol="P1_fixed_prototype",
        views=out_views,
        is_conflict=is_conflict,
        corrupted_view=corrupted_view,
        rate=float(rate),
        meta={"n_corrupted": int(corr_idx.size), "prototype_indices": first_idx_by_class},
    )


def inject_p2_random_other_class(
    test_views: list[np.ndarray],
    test_y: np.ndarray,
    rate: float,
    seed: int = 42,
) -> ConflictBatch:
    """P2 (genuine conflict): replace random view v* with random test sample of any class y' != y."""
    n, n_views = _validate_test_inputs(test_views, test_y)
    classes = np.unique(test_y)
    if classes.size < 2:
        raise ValueError("P2 requires at least 2 classes in test_y")

    other_pool_by_class: dict[int, np.ndarray] = {
        int(cls): np.flatnonzero(test_y != cls) for cls in classes
    }

    rng = np.random.default_rng(seed)
    corr_idx = _sample_corrupted_indices(n, rate, rng)
    out_views = [v.astype(np.float32, copy=True) for v in test_views]
    is_conflict = np.zeros(n, dtype=bool)
    corrupted_view = np.full(n, -1, dtype=np.int64)

    for i in corr_idx:
        v_star = int(rng.integers(0, n_views))
        pool = other_pool_by_class[int(test_y[i])]
        donor_idx = int(pool[int(rng.integers(0, pool.size))])
        out_views[v_star][i] = test_views[v_star][donor_idx]
        is_conflict[i] = True
        corrupted_view[i] = v_star

    return ConflictBatch(
        protocol="P2_random_other_class",
        views=out_views,
        is_conflict=is_conflict,
        corrupted_view=corrupted_view,
        rate=float(rate),
        meta={"n_corrupted": int(corr_idx.size)},
    )


def inject_p3_gaussian_noise(
    test_views: list[np.ndarray],
    rate: float,
    sigma: float,
    seed: int = 42,
) -> ConflictBatch:
    """P3 (sensor noise): add N(0, sigma^2 I) to a random view v* on pre-scaled test views."""
    if sigma < 0.0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    n, n_views = _validate_test_inputs(test_views, None)

    rng = np.random.default_rng(seed)
    corr_idx = _sample_corrupted_indices(n, rate, rng)
    out_views = [v.astype(np.float32, copy=True) for v in test_views]
    is_conflict = np.zeros(n, dtype=bool)
    corrupted_view = np.full(n, -1, dtype=np.int64)

    for i in corr_idx:
        v_star = int(rng.integers(0, n_views))
        noise = rng.normal(loc=0.0, scale=sigma, size=out_views[v_star][i].shape).astype(np.float32)
        out_views[v_star][i] = out_views[v_star][i] + noise
        is_conflict[i] = True
        corrupted_view[i] = v_star

    return ConflictBatch(
        protocol="P3_gaussian_noise",
        views=out_views,
        is_conflict=is_conflict,
        corrupted_view=corrupted_view,
        rate=float(rate),
        sigma=float(sigma),
        meta={"n_corrupted": int(corr_idx.size)},
    )


def _build_aux_mlp(in_dim: int, n_classes: int, hidden_dim: int):
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, n_classes),
    )


@dataclass(frozen=True)
class P4SelectionResult:
    """Result of unbiased P4 natural-disagreement filtering on clean test data."""

    aux_seed: int
    is_disagreement: np.ndarray     # bool (N_test,)
    qualifying_fraction: float
    qualified: bool                 # True iff qualifying_fraction >= min_qualifying_fraction
    aux_view_preds: np.ndarray      # int (V, N_test)
    min_qualifying_fraction: float


def select_p4_natural_disagreement(
    train_views: list[np.ndarray],
    train_y: np.ndarray,
    val_tune_views: list[np.ndarray],
    val_tune_y: np.ndarray,
    test_views: list[np.ndarray],
    n_classes: int,
    aux_seed: int = 100,
    forbidden_seeds: tuple[int, ...] = (0, 1, 2),
    min_qualifying_fraction: float = 0.05,
    hidden_dim: int = 128,
    max_epochs: int = 100,
    patience: int = 15,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: str = "cpu",
) -> P4SelectionResult:
    """Train separate auxiliary per-view CE MLPs (seed=100, never B1's heads) and flag disagreeing clean test samples."""
    if aux_seed in forbidden_seeds:
        raise ValueError(
            f"aux_seed={aux_seed} collides with B1 training seeds {forbidden_seeds}; "
            "must remain independent to avoid circular B5 advantage."
        )
    n_test, n_views = _validate_test_inputs(test_views, None)
    if n_views < 2:
        raise ValueError("P4 natural disagreement requires at least 2 views")

    import torch
    import torch.nn as nn

    torch.manual_seed(aux_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(aux_seed)
    gen = torch.Generator().manual_seed(aux_seed)

    criterion = nn.CrossEntropyLoss()
    aux_preds = np.zeros((n_views, n_test), dtype=np.int64)
    n_train = int(train_y.shape[0])

    for v_idx in range(n_views):
        x_tr = torch.tensor(train_views[v_idx], dtype=torch.float32, device=device)
        y_tr = torch.tensor(train_y, dtype=torch.long, device=device)
        x_va = torch.tensor(val_tune_views[v_idx], dtype=torch.float32, device=device)
        y_va = torch.tensor(val_tune_y, dtype=torch.long, device=device)
        x_te = torch.tensor(test_views[v_idx], dtype=torch.float32, device=device)

        model = _build_aux_mlp(int(x_tr.shape[1]), n_classes, hidden_dim=hidden_dim).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        best_loss = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        stale = 0

        for _ in range(max_epochs):
            model.train()
            perm = torch.randperm(n_train, generator=gen).to(device)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                loss = criterion(model(x_tr[idx]), y_tr[idx])
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_loss = float(criterion(model(x_va), y_va).item())
            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        with torch.no_grad():
            aux_preds[v_idx] = torch.argmax(model(x_te), dim=1).cpu().numpy()
        del x_tr, y_tr, x_va, y_va, x_te

    disagree = np.any(aux_preds != aux_preds[0:1, :], axis=0)
    frac = float(np.mean(disagree))
    return P4SelectionResult(
        aux_seed=aux_seed,
        is_disagreement=disagree,
        qualifying_fraction=frac,
        qualified=(frac >= min_qualifying_fraction),
        aux_view_preds=aux_preds,
        min_qualifying_fraction=min_qualifying_fraction,
    )
