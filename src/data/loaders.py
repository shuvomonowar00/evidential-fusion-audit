"""Multi-view tabular dataset loaders, checksum helpers, and dimension validators."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat


@dataclass(frozen=True)
class MultiViewDataset:
    """Standardized in-memory representation of a multi-view tabular dataset."""

    ds_id: str
    name: str
    views: list[np.ndarray]
    y: np.ndarray
    source_path: Path
    sha256: str
    raw_label_values: list[Any] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return int(self.y.shape[0])

    @property
    def n_classes(self) -> int:
        return int(np.unique(self.y).size)

    @property
    def n_views(self) -> int:
        return len(self.views)

    @property
    def view_dims(self) -> list[int]:
        return [int(v.shape[1]) for v in self.views]

    @property
    def total_dim(self) -> int:
        return sum(self.view_dims)


# Candidate filename stems per dataset ID across RCML, TMC, YilinZhang107, and UCI mirrors.
DATASET_FILENAME_CANDIDATES: dict[str, list[str]] = {
    "DS1": ["Handwritten.mat", "handwritten.mat", "hw.mat", "mfeat.mat", "DS1.mat", "Handwritten.npz", "mfeat"],
    "DS2": ["Scene15.mat", "scene15.mat", "15-Scene.mat", "Scene-15.mat", "DS2.mat", "Scene15.npz"],
    "DS3": ["Caltech-20.mat", "Caltech20.mat", "caltech20.mat", "Caltech101-20.mat", "Caltech-6V.mat", "DS3.mat", "Caltech20.npz"],
    "DS4": ["LandUse-21.mat", "LandUse_21.mat", "landuse21.mat", "LandUse21.mat", "UC_Merced.mat", "DS4.mat", "LandUse21.npz"],
    "DS5": ["HMDB51.mat", "hmdb51.mat", "HMDB.mat", "DS5.mat", "HMDB51.npz"],
    "DS6": ["CUB.mat", "cub.mat", "CUB-10.mat", "cub_googlenet_doc2vec_c10.mat", "CUB10.mat", "DS6.mat", "CUB10.npz"],
    "DS7": ["Animal.mat", "animal.mat", "AwA.mat", "awa.mat", "DS7.mat", "Animal.npz"],
    "DS8": ["NUS-WIDE-OBJECT.mat", "NUSWIDEOBJ.mat", "nuswide.mat", "NUS_WIDE.mat", "NUSWIDE.mat", "DS8.mat", "NUSWIDE.npz"],
    "DS9": ["luma_id_frozen.npz", "DS9_id.npz", "LUMA_frozen.npz"],
}

UCI_MFEAT_FILES: list[tuple[str, int]] = [
    ("mfeat-fou", 76),
    ("mfeat-fac", 216),
    ("mfeat-kar", 64),
    ("mfeat-pix", 240),
    ("mfeat-zer", 47),
    ("mfeat-mor", 6),
]

_IGNORED_MAT_KEYS = {"__header__", "__version__", "__globals__", "#refs#", "#subsystem#"}
_FEATURE_CONTAINER_KEYS = ("X", "x", "data", "fea", "features", "views")
_LABEL_KEYS = ("Y", "y", "gt", "gnd", "label", "labels", "target", "targets", "truth", "class")


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file or deterministically over a directory of files."""
    if path.is_dir():
        digest = hashlib.sha256()
        for child in sorted(p for p in path.rglob("*") if p.is_file()):
            rel = child.relative_to(path).as_posix().encode("utf-8")
            digest.update(rel)
            digest.update(compute_sha256(child).encode("utf-8"))
        return digest.hexdigest()

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_dataset_path(data_dir: Path, ds_id: str, luma_dir: Path | None = None) -> Path | None:
    """Locate raw dataset file or UCI directory for ds_id inside data_dir (or luma_dir for DS9)."""
    search_roots = [luma_dir] if (ds_id == "DS9" and luma_dir is not None) else [data_dir]
    candidates = DATASET_FILENAME_CANDIDATES.get(ds_id, [f"{ds_id}.mat", f"{ds_id}.npz"])

    for root in search_roots:
        if root is None or not root.exists():
            continue
        # Direct matches at root or inside a ds_id subfolder
        for sub_root in [root, root / ds_id, root / ds_id.lower()]:
            if not sub_root.exists():
                continue
            for name in candidates:
                candidate = sub_root / name
                if candidate.exists():
                    return candidate
            # Fallback: check if UCI mfeat-* files sit directly inside sub_root for DS1
            if ds_id == "DS1" and all((sub_root / fname).is_file() for fname, _ in UCI_MFEAT_FILES):
                return sub_root

    # Kaggle fallback: handle /kaggle/input/datasets/<user>/<slug>/ or custom dataset slugs
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for name in candidates:
            hits = sorted(kaggle_input.rglob(name))
            if hits:
                return hits[0]
    return None


def _normalize_labels(raw_y: np.ndarray) -> tuple[np.ndarray, list[Any]]:
    """Convert raw labels (1D, column/row vector, or one-hot) into contiguous 0..K-1 int64."""
    arr = np.asarray(raw_y)
    if arr.ndim == 2 and min(arr.shape) > 1:
        # One-hot / indicator matrix -> argmax class index
        arr = np.argmax(arr, axis=1 if arr.shape[0] >= arr.shape[1] else 0)
    else:
        arr = arr.reshape(-1)
    unique_vals, inverse = np.unique(arr, return_inverse=True)
    return inverse.astype(np.int64), unique_vals.tolist()


def _orient_view(arr: np.ndarray, n_samples: int, expected_dim: int | None = None) -> np.ndarray:
    """Orient a 2D view array as (n_samples, d_v) float32."""
    mat = np.asarray(arr)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D view array, got shape {mat.shape}")
    if mat.shape[0] == n_samples and (expected_dim is None or mat.shape[1] == expected_dim):
        return mat.astype(np.float32, copy=False)
    if mat.shape[1] == n_samples and (expected_dim is None or mat.shape[0] == expected_dim):
        return mat.T.astype(np.float32, copy=False)
    if mat.shape[0] == n_samples:
        return mat.astype(np.float32, copy=False)
    if mat.shape[1] == n_samples:
        return mat.T.astype(np.float32, copy=False)
    raise ValueError(
        f"View shape {mat.shape} does not match expected sample count N={n_samples}"
        + (f" or expected dim={expected_dim}" if expected_dim is not None else "")
    )


def _extract_presplit_scipy_mat(
    raw: dict[str, Any], keys: list[str], expected_dims: list[int] | None
) -> tuple[list[np.ndarray], np.ndarray, list[Any]] | None:
    """Handle pre-split .mat files (e.g. gt_train/gt_test + x1_train/x1_test or X_train/X_test)."""
    lower_map = {k.lower(): k for k in keys}
    y_pair = None
    for lk in _LABEL_KEYS:
        tr_k, te_k = f"{lk.lower()}_train", f"{lk.lower()}_test"
        if tr_k in lower_map and te_k in lower_map:
            y_pair = (raw[lower_map[tr_k]], raw[lower_map[te_k]])
            break
    if y_pair is None:
        return None

    y_train, _ = _normalize_labels(y_pair[0])
    y_test, _ = _normalize_labels(y_pair[1])
    raw_y_combined = np.concatenate([np.asarray(y_pair[0]).reshape(-1), np.asarray(y_pair[1]).reshape(-1)], axis=0)
    y, raw_label_vals = _normalize_labels(raw_y_combined)
    n_train, n_test = int(y_train.shape[0]), int(y_test.shape[0])

    # Case A: cell/object arrays X_train & X_test (or data_train & data_test)
    for fk in _FEATURE_CONTAINER_KEYS:
        tr_k, te_k = f"{fk.lower()}_train", f"{fk.lower()}_test"
        if tr_k in lower_map and te_k in lower_map:
            tr_obj, te_obj = raw[lower_map[tr_k]], raw[lower_map[te_k]]
            if isinstance(tr_obj, np.ndarray) and tr_obj.dtype == object and isinstance(te_obj, np.ndarray) and te_obj.dtype == object:
                tr_list = [np.asarray(item) for item in tr_obj.reshape(-1)]
                te_list = [np.asarray(item) for item in te_obj.reshape(-1)]
                views = []
                for idx, (va, vb) in enumerate(zip(tr_list, te_list)):
                    exp_d = expected_dims[idx] if (expected_dims and idx < len(expected_dims)) else None
                    views.append(
                        np.concatenate(
                            [_orient_view(va, n_train, exp_d), _orient_view(vb, n_test, exp_d)],
                            axis=0,
                        )
                    )
                return views, y, raw_label_vals

    # Case B: per-view keys such as x1_train / x1_test, x2_train / x2_test, ...
    import re

    train_view_map: dict[tuple[str, int], np.ndarray] = {}
    test_view_map: dict[tuple[str, int], np.ndarray] = {}
    for k in keys:
        m = re.fullmatch(r"([a-zA-Z]+?)_?(\d+)_(train|test)", k)
        if m and m.group(1).lower() in {"x", "view", "v", "fea", "data"}:
            slot = (m.group(1).lower(), int(m.group(2)))
            if m.group(3) == "train":
                train_view_map[slot] = np.asarray(raw[k])
            else:
                test_view_map[slot] = np.asarray(raw[k])

    common_slots = sorted(set(train_view_map.keys()) & set(test_view_map.keys()), key=lambda t: (t[1], t[0]))
    if not common_slots:
        return None

    views = []
    for idx, slot in enumerate(common_slots):
        exp_d = expected_dims[idx] if (expected_dims and idx < len(expected_dims)) else None
        v_tr = _orient_view(train_view_map[slot], n_train, exp_d)
        v_te = _orient_view(test_view_map[slot], n_test, exp_d)
        views.append(np.concatenate([v_tr, v_te], axis=0))
    return views, y, raw_label_vals


def _extract_from_scipy_mat(
    mat_path: Path, expected_samples: int | None, expected_dims: list[int] | None
) -> tuple[list[np.ndarray], np.ndarray, list[Any]]:
    """Load views and labels from a MATLAB v5/v7 .mat file."""
    raw = loadmat(str(mat_path))
    keys = [k for k in raw.keys() if k not in _IGNORED_MAT_KEYS]

    presplit = _extract_presplit_scipy_mat(raw, keys, expected_dims)
    if presplit is not None:
        return presplit

    # 1. Find labels
    raw_y = None
    for lk in _LABEL_KEYS:
        if lk in raw:
            raw_y = raw[lk]
            break
    if raw_y is None:
        # Case-insensitive fallback
        lower_map = {k.lower(): k for k in keys}
        for lk in _LABEL_KEYS:
            if lk.lower() in lower_map:
                raw_y = raw[lower_map[lk.lower()]]
                break
    if raw_y is None:
        raise KeyError(f"No label key found in {mat_path.name}; available keys={keys}")

    y, raw_label_vals = _normalize_labels(raw_y)
    n_samples = expected_samples or int(y.shape[0])
    if y.shape[0] != n_samples:
        # Allow verification step to catch N mismatches cleanly
        n_samples = int(y.shape[0])

    # 2. Find view matrices
    raw_views: list[np.ndarray] = []
    container = None
    for fk in _FEATURE_CONTAINER_KEYS:
        if fk in raw:
            container = raw[fk]
            break
    if container is None:
        lower_map = {k.lower(): k for k in keys}
        for fk in _FEATURE_CONTAINER_KEYS:
            if fk.lower() in lower_map:
                container = raw[lower_map[fk.lower()]]
                break

    if container is not None and isinstance(container, np.ndarray) and container.dtype == object:
        # Object / cell array (1, V) or (V, 1)
        for item in container.reshape(-1):
            raw_views.append(np.asarray(item))
    else:
        # Look for per-view keys such as x1..xV, X1..XV, view1..viewV, or 2D arrays matching n_samples
        view_candidates: list[tuple[str, np.ndarray]] = []
        for k in sorted(keys):
            val = raw[k]
            if isinstance(val, np.ndarray) and val.ndim == 2 and min(val.shape) > 1 and n_samples in val.shape:
                view_candidates.append((k, val))
        if not view_candidates and container is not None and isinstance(container, np.ndarray):
            view_candidates.append(("container", container))
        raw_views = [v for _, v in view_candidates]

    if not raw_views:
        raise KeyError(f"No multi-view feature arrays found in {mat_path.name}; keys={keys}")

    oriented: list[np.ndarray] = []
    for idx, v_arr in enumerate(raw_views):
        exp_d = expected_dims[idx] if (expected_dims and idx < len(expected_dims)) else None
        oriented.append(_orient_view(v_arr, n_samples=n_samples, expected_dim=exp_d))
    return oriented, y, raw_label_vals


def _extract_from_h5_mat(
    mat_path: Path, expected_samples: int | None, expected_dims: list[int] | None
) -> tuple[list[np.ndarray], np.ndarray, list[Any]]:
    """Load views and labels from a MATLAB v7.3 HDF5 .mat file via h5py."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            f"{mat_path.name} is a MATLAB v7.3 HDF5 file, which requires 'h5py'. Install h5py first."
        ) from exc

    with h5py.File(str(mat_path), "r") as fh:
        keys = [k for k in fh.keys() if k not in _IGNORED_MAT_KEYS]
        raw_y = None
        for lk in _LABEL_KEYS:
            if lk in fh:
                raw_y = np.asarray(fh[lk])
                break
        if raw_y is None:
            lower_map = {k.lower(): k for k in keys}
            for lk in _LABEL_KEYS:
                if lk.lower() in lower_map:
                    raw_y = np.asarray(fh[lower_map[lk.lower()]])
                    break
        if raw_y is None:
            raise KeyError(f"No label key found in HDF5 {mat_path.name}; keys={keys}")

        y, raw_label_vals = _normalize_labels(raw_y)
        n_samples = int(y.shape[0])

        raw_views: list[np.ndarray] = []
        container_key = next((fk for fk in _FEATURE_CONTAINER_KEYS if fk in fh), None)
        if container_key is not None and isinstance(fh[container_key], h5py.Dataset):
            ds = fh[container_key]
            if ds.dtype == h5py.ref_dtype:
                for ref in np.asarray(ds).reshape(-1):
                    raw_views.append(np.asarray(fh[ref]))
            elif ds.ndim == 2:
                raw_views.append(np.asarray(ds))
        elif container_key is not None and isinstance(fh[container_key], h5py.Group):
            grp = fh[container_key]
            for sub_k in sorted(grp.keys()):
                raw_views.append(np.asarray(grp[sub_k]))
        else:
            for k in sorted(keys):
                obj = fh[k]
                if isinstance(obj, h5py.Dataset) and obj.ndim == 2 and min(obj.shape) > 1 and n_samples in obj.shape:
                    raw_views.append(np.asarray(obj))

    if not raw_views:
        raise KeyError(f"No multi-view feature arrays found in HDF5 {mat_path.name}; keys={keys}")

    oriented: list[np.ndarray] = []
    for idx, v_arr in enumerate(raw_views):
        exp_d = expected_dims[idx] if (expected_dims and idx < len(expected_dims)) else None
        oriented.append(_orient_view(v_arr, n_samples=n_samples, expected_dim=exp_d))
    return oriented, y, raw_label_vals


def _load_uci_mfeat_dir(mfeat_dir: Path) -> tuple[list[np.ndarray], np.ndarray, list[Any]]:
    """Load UCI Multiple Features (#72) raw text files (mfeat-fou..mfeat-mor)."""
    views: list[np.ndarray] = []
    for fname, exp_dim in UCI_MFEAT_FILES:
        fpath = mfeat_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing UCI mfeat file: {fpath}")
        arr = np.loadtxt(str(fpath), dtype=np.float32)
        if arr.shape != (2000, exp_dim):
            raise ValueError(f"Unexpected shape {arr.shape} in {fpath}, expected (2000, {exp_dim})")
        views.append(arr)
    # UCI #72 specification: 2,000 instances ordered as 200 patterns per digit class 0..9
    y = np.repeat(np.arange(10, dtype=np.int64), 200)
    return views, y, list(range(10))


def _load_npz(npz_path: Path) -> tuple[list[np.ndarray], np.ndarray, list[Any]]:
    """Load standardized .npz archive containing y and view_0..view_{V-1} (or X_0..)."""
    with np.load(str(npz_path), allow_pickle=False) as data:
        if "y" not in data:
            raise KeyError(f"Missing 'y' array in {npz_path.name}; keys={list(data.keys())}")
        y, raw_label_vals = _normalize_labels(data["y"])
        view_keys = sorted(
            [k for k in data.keys() if k.startswith("view_") or k.startswith("X_")],
            key=lambda s: int(s.split("_")[1]),
        )
        if not view_keys:
            raise KeyError(f"No 'view_*' or 'X_*' arrays found in {npz_path.name}")
        views = [np.asarray(data[k], dtype=np.float32) for k in view_keys]
    return views, y, raw_label_vals


def load_luma_ood_views(luma_dir: Path) -> tuple[list[np.ndarray], np.ndarray]:
    """Load held-out DS9 LUMA OOD frozen views and raw OOD labels."""
    ood_path = luma_dir / "luma_ood_frozen.npz"
    if not ood_path.exists():
        kaggle_input = Path("/kaggle/input")
        if kaggle_input.exists():
            hits = sorted(kaggle_input.rglob("luma_ood_frozen.npz"))
            if hits:
                ood_path = hits[0]
    if not ood_path.exists():
        raise FileNotFoundError(f"Missing DS9 OOD archive: {ood_path}")
    with np.load(str(ood_path), allow_pickle=False) as data:
        y_ood = np.asarray(data["y"], dtype=np.int64).reshape(-1)
        view_keys = sorted(
            [k for k in data.keys() if k.startswith("view_") or k.startswith("X_")],
            key=lambda s: int(s.split("_")[1]),
        )
        views = [np.asarray(data[k], dtype=np.float32) for k in view_keys]
    return views, y_ood


def load_multiview_dataset(
    ds_id: str,
    data_dir: Path,
    datasets_cfg: dict[str, Any],
    luma_dir: Path | None = None,
    path_override: Path | None = None,
) -> MultiViewDataset:
    """Load a multi-view dataset (DS1-DS9) into standardized (views, y) format."""
    ds_meta = datasets_cfg.get("main_datasets", {}).get(ds_id) or datasets_cfg.get("external_validity", {}).get(ds_id)
    if ds_meta is None:
        raise KeyError(f"Unknown dataset ID {ds_id!r} in configs/datasets.yaml")

    source_path = path_override.resolve() if path_override else find_dataset_path(data_dir, ds_id, luma_dir=luma_dir)
    if source_path is None or not source_path.exists():
        raise FileNotFoundError(
            f"Could not find dataset file for {ds_id} ({ds_meta['name']}) in "
            f"{luma_dir if ds_id == 'DS9' else data_dir}"
        )

    expected_samples = ds_meta.get("samples") or ds_meta.get("id_samples")
    expected_dims = ds_meta.get("view_dims")

    if source_path.is_dir():
        views, y, raw_label_vals = _load_uci_mfeat_dir(source_path)
    elif source_path.suffix.lower() == ".npz":
        views, y, raw_label_vals = _load_npz(source_path)
    elif source_path.suffix.lower() == ".mat":
        try:
            views, y, raw_label_vals = _extract_from_scipy_mat(source_path, expected_samples, expected_dims)
        except NotImplementedError:
            # scipy.io.loadmat raises NotImplementedError for MATLAB v7.3 HDF5 files
            views, y, raw_label_vals = _extract_from_h5_mat(source_path, expected_samples, expected_dims)
    else:
        raise ValueError(f"Unsupported dataset format for {ds_id}: {source_path}")

    return MultiViewDataset(
        ds_id=ds_id,
        name=ds_meta["name"],
        views=views,
        y=y,
        source_path=source_path,
        sha256=compute_sha256(source_path),
        raw_label_values=raw_label_vals,
    )


def validate_dataset(dataset: MultiViewDataset, expected_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate observed dimensions, sample/class counts, and numeric integrity against datasets.yaml."""
    exp_samples = expected_cfg.get("samples") or expected_cfg.get("id_samples")
    exp_classes = expected_cfg.get("classes") or expected_cfg.get("id_classes")
    exp_views = expected_cfg.get("views")
    exp_view_dims = expected_cfg.get("view_dims")
    exp_total_dim = expected_cfg.get("total_dim")

    errors: list[str] = []
    warnings: list[str] = []

    if exp_samples is not None and dataset.n_samples != exp_samples:
        errors.append(f"n_samples={dataset.n_samples} != expected {exp_samples}")
    if exp_classes is not None and dataset.n_classes != exp_classes:
        errors.append(f"n_classes={dataset.n_classes} != expected {exp_classes}")
    if exp_views is not None and dataset.n_views != exp_views:
        errors.append(f"n_views={dataset.n_views} != expected {exp_views}")

    # Explicit Step 0 guard against Scene15 (119d) vs LandUse-21 (605d) swap
    if dataset.ds_id == "DS2":
        if dataset.total_dim == 605 or sorted(dataset.view_dims) == [40, 53, 512]:
            errors.append(
                f"Scene15 dimension mismatch: observed {dataset.view_dims} (total={dataset.total_dim}), "
                "which matches the 605d LandUse-21 swap rather than canonical Scene15 119d [20, 59, 40]."
            )

    if exp_view_dims is not None:
        if dataset.view_dims != list(exp_view_dims):
            if sorted(dataset.view_dims) == sorted(exp_view_dims):
                warnings.append(
                    f"view_dims order {dataset.view_dims} differs from config order {exp_view_dims} (same set of dims)."
                )
            else:
                errors.append(f"view_dims={dataset.view_dims} != expected {list(exp_view_dims)}")
    if exp_total_dim is not None and dataset.total_dim != exp_total_dim:
        errors.append(f"total_dim={dataset.total_dim} != expected {exp_total_dim}")

    # Numeric sanity checks
    nan_views = [i for i, v in enumerate(dataset.views) if not np.isfinite(v).all()]
    if nan_views:
        errors.append(f"Non-finite (NaN/Inf) entries found in views: {nan_views}")

    zero_var_counts = [int((np.var(v, axis=0) == 0).sum()) for v in dataset.views]
    if any(c > 0 for c in zero_var_counts):
        warnings.append(f"Zero-variance feature counts per view: {zero_var_counts}")

    class_counts = np.bincount(dataset.y)
    min_class_count = int(class_counts.min())
    max_class_count = int(class_counts.max())

    return {
        "ds_id": dataset.ds_id,
        "name": dataset.name,
        "source_path": str(dataset.source_path),
        "sha256": dataset.sha256,
        "license": expected_cfg.get("license", "UNKNOWN"),
        "source_url": expected_cfg.get("source_url", ""),
        "observed": {
            "n_samples": dataset.n_samples,
            "n_classes": dataset.n_classes,
            "n_views": dataset.n_views,
            "view_dims": dataset.view_dims,
            "total_dim": dataset.total_dim,
            "min_class_count": min_class_count,
            "max_class_count": max_class_count,
            "raw_label_sample": dataset.raw_label_values[:5],
        },
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }
