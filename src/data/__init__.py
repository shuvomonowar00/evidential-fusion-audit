"""Data loaders (.mat / UCI / frozen LUMA), split utilities, and strictly train-only scalers."""

from src.data.loaders import (
    DATASET_FILENAME_CANDIDATES,
    MultiViewDataset,
    compute_sha256,
    find_dataset_path,
    load_multiview_dataset,
    validate_dataset,
)
from src.data.splits import (
    SplitIndices,
    load_dataset_splits,
    make_stratified_split,
    save_dataset_splits,
)

__all__ = [
    "DATASET_FILENAME_CANDIDATES",
    "MultiViewDataset",
    "SplitIndices",
    "compute_sha256",
    "find_dataset_path",
    "load_dataset_splits",
    "load_multiview_dataset",
    "make_stratified_split",
    "save_dataset_splits",
    "validate_dataset",
]
