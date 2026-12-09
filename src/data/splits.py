"""Deterministic stratified 60/10/10/20 split generation and verification utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class SplitIndices:
    """Disjoint, sorted index arrays for one (dataset, split_seed) fold."""

    seed: int
    train: np.ndarray
    val_tune: np.ndarray
    val_cal: np.ndarray
    test: np.ndarray

    def validate(self, y: np.ndarray) -> dict[str, Any]:
        """Verify disjointness, full coverage, and stratified class presence."""
        n = int(y.shape[0])
        parts = {
            "train": self.train,
            "val_tune": self.val_tune,
            "val_cal": self.val_cal,
            "test": self.test,
        }
        sets = {k: set(v.tolist()) for k, v in parts.items()}

        # Pairwise disjointness
        names = list(sets.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                overlap = sets[names[i]] & sets[names[j]]
                if overlap:
                    raise AssertionError(f"Split overlap between {names[i]} and {names[j]}: {len(overlap)} indices")

        union = set().union(*sets.values())
        if len(union) != n or union != set(range(n)):
            raise AssertionError(f"Split union size {len(union)} does not cover 0..{n - 1}")

        n_classes = int(np.unique(y).size)
        global_props = np.bincount(y, minlength=n_classes) / float(n)
        max_prop_diff: dict[str, float] = {}
        min_class_counts: dict[str, int] = {}

        for name, idx in parts.items():
            counts = np.bincount(y[idx], minlength=n_classes)
            min_class_counts[name] = int(counts.min())
            if counts.min() == 0:
                raise AssertionError(f"Split {name} (seed={self.seed}) is missing at least one class")
            props = counts / float(len(idx))
            max_prop_diff[name] = float(np.max(np.abs(props - global_props)))

        return {
            "seed": self.seed,
            "sizes": {k: int(len(v)) for k, v in parts.items()},
            "min_class_count": min_class_counts,
            "max_class_prop_deviation": max_prop_diff,
        }


def make_stratified_split(
    y: np.ndarray,
    seed: int,
    train_ratio: float = 0.60,
    val_tune_ratio: float = 0.10,
    val_cal_ratio: float = 0.10,
    test_ratio: float = 0.20,
) -> SplitIndices:
    """Partition indices into stratified 60% train / 10% val_tune / 10% val_cal / 20% test."""
    total_ratio = train_ratio + val_tune_ratio + val_cal_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-8:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    n = int(y.shape[0])
    all_idx = np.arange(n, dtype=np.int64)

    train_idx, rest_idx = train_test_split(
        all_idx,
        test_size=(1.0 - train_ratio),
        stratify=y,
        random_state=seed,
    )

    val_total_ratio = val_tune_ratio + val_cal_ratio
    test_frac_of_rest = test_ratio / (val_total_ratio + test_ratio)
    val_all_idx, test_idx = train_test_split(
        rest_idx,
        test_size=test_frac_of_rest,
        stratify=y[rest_idx],
        random_state=seed,
    )

    cal_frac_of_val = val_cal_ratio / val_total_ratio
    val_tune_idx, val_cal_idx = train_test_split(
        val_all_idx,
        test_size=cal_frac_of_val,
        stratify=y[val_all_idx],
        random_state=seed,
    )

    split = SplitIndices(
        seed=seed,
        train=np.sort(train_idx),
        val_tune=np.sort(val_tune_idx),
        val_cal=np.sort(val_cal_idx),
        test=np.sort(test_idx),
    )
    split.validate(y)
    return split


def save_dataset_splits(out_path: Path, y: np.ndarray, splits: list[SplitIndices]) -> None:
    """Persist all split seeds for a dataset into a single compressed .npz file."""
    payload: dict[str, np.ndarray] = {"y": np.asarray(y, dtype=np.int64)}
    for sp in splits:
        payload[f"seed_{sp.seed}_train"] = sp.train
        payload[f"seed_{sp.seed}_val_tune"] = sp.val_tune
        payload[f"seed_{sp.seed}_val_cal"] = sp.val_cal
        payload[f"seed_{sp.seed}_test"] = sp.test

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), **payload)


def load_dataset_splits(splits_dir: Path, ds_id: str, seed: int, expected_y: np.ndarray | None = None) -> SplitIndices:
    """Load committed split indices for (ds_id, seed) and optionally verify label vector match."""
    path = splits_dir / f"{ds_id}_splits.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing committed split file: {path}")

    with np.load(str(path), allow_pickle=False) as data:
        if expected_y is not None and not np.array_equal(data["y"], np.asarray(expected_y, dtype=np.int64)):
            raise ValueError(f"Label vector mismatch between loaded {ds_id} and committed split file {path.name}")
        split = SplitIndices(
            seed=seed,
            train=np.asarray(data[f"seed_{seed}_train"], dtype=np.int64),
            val_tune=np.asarray(data[f"seed_{seed}_val_tune"], dtype=np.int64),
            val_cal=np.asarray(data[f"seed_{seed}_val_cal"], dtype=np.int64),
            test=np.asarray(data[f"seed_{seed}_test"], dtype=np.int64),
        )
    if expected_y is not None:
        split.validate(expected_y)
    return split
