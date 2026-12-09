"""Phase 0 (P0.3): Generate & commit deterministic 60/10/10/20 splits for seeds [42, 123, 999]."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _bootstrap_sys_path() -> Path:
    here = Path(__file__).resolve()
    exp_root = here.parents[2]
    if str(exp_root) not in sys.path:
        sys.path.insert(0, str(exp_root))
    return exp_root


_bootstrap_sys_path()

from src.data.loaders import compute_sha256, load_multiview_dataset, validate_dataset  # noqa: E402
from src.data.splits import make_stratified_split, save_dataset_splits  # noqa: E402
from src.utils.env import resolve_environment  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic 60/10/10/20 stratified splits.")
    parser.add_argument("--mode", default="auto", choices=["auto", "kaggle", "colab", "local"])
    parser.add_argument("--data-dir", default=None, help="Override raw dataset directory.")
    parser.add_argument("--luma-dir", default=None, help="Override frozen LUMA directory.")
    parser.add_argument("--out-dir", default=None, help="Output splits directory (default: experimentation/splits).")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["DS1", "DS2", "DS3", "DS4", "DS5", "DS6", "DS7", "DS8", "DS9"],
        help="Dataset IDs to split (default: DS1..DS9).",
    )
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any target dataset is missing or invalid.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ctx = resolve_environment(mode=args.mode, seed=42, data_dir_override=args.data_dir)
    luma_dir = Path(args.luma_dir).resolve() if args.luma_dir else ctx.luma_dir
    splits_dir = Path(args.out_dir).resolve() if args.out_dir else (ctx.exp_root / "splits")
    splits_cfg = ctx.configs["datasets"]["splits"]
    datasets_cfg = ctx.configs["datasets"]

    split_seeds: list[int] = [int(s) for s in splits_cfg["split_seeds"]]
    train_ratio = float(splits_cfg["train_ratio"])
    val_tune_ratio = float(splits_cfg["val_tune_ratio"])
    val_cal_ratio = float(splits_cfg["val_cal_ratio"])
    test_ratio = float(splits_cfg["test_ratio"])

    print("=== Phase 0 (P0.3) Deterministic Stratified Split Generation ===")
    print(f"Seeds: {split_seeds} | Ratios: {train_ratio}/{val_tune_ratio}/{val_cal_ratio}/{test_ratio}")
    print(f"Splits Dir: {splits_dir}")
    print("-" * 88)

    manifest_entries: list[dict[str, Any]] = []
    n_generated = 0
    n_missing = 0
    n_failed = 0

    for ds_id in args.datasets:
        ds_meta = datasets_cfg["main_datasets"].get(ds_id) or datasets_cfg["external_validity"].get(ds_id)
        if ds_meta is None:
            print(f"[{ds_id}] UNKNOWN dataset ID")
            n_failed += 1
            continue

        try:
            ds = load_multiview_dataset(ds_id, data_dir=ctx.data_dir, datasets_cfg=datasets_cfg, luma_dir=luma_dir)
            val_report = validate_dataset(ds, ds_meta)
            if not val_report["passed"]:
                raise ValueError(f"Dataset validation failed before split generation: {val_report['errors']}")

            splits = []
            seed_reports = []
            for seed in split_seeds:
                sp = make_stratified_split(
                    ds.y,
                    seed=seed,
                    train_ratio=train_ratio,
                    val_tune_ratio=val_tune_ratio,
                    val_cal_ratio=val_cal_ratio,
                    test_ratio=test_ratio,
                )
                splits.append(sp)
                seed_reports.append(sp.validate(ds.y))

            out_npz = splits_dir / f"{ds_id}_splits.npz"
            save_dataset_splits(out_npz, ds.y, splits)
            npz_sha = compute_sha256(out_npz)
            n_generated += 1

            s0 = seed_reports[0]["sizes"]
            print(
                f"[{ds_id}] SAVED   | train={s0['train']} val_tune={s0['val_tune']} "
                f"val_cal={s0['val_cal']} test={s0['test']} | sha256={npz_sha[:12]}..."
            )
            manifest_entries.append(
                {
                    "ds_id": ds_id,
                    "status": "GENERATED",
                    "split_file": out_npz.name,
                    "split_sha256": npz_sha,
                    "source_sha256": ds.sha256,
                    "n_samples": ds.n_samples,
                    "n_classes": ds.n_classes,
                    "seed_reports": seed_reports,
                }
            )
        except FileNotFoundError as exc:
            n_missing += 1
            print(f"[{ds_id}] MISSING | {exc}")
            manifest_entries.append({"ds_id": ds_id, "status": "MISSING", "error": str(exc)})
        except Exception as exc:
            n_failed += 1
            print(f"[{ds_id}] ERROR   | {type(exc).__name__}: {exc}")
            manifest_entries.append({"ds_id": ds_id, "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"})

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": ctx.git_commit,
        "split_seeds": split_seeds,
        "ratios": {
            "train": train_ratio,
            "val_tune": val_tune_ratio,
            "val_cal": val_cal_ratio,
            "test": test_ratio,
        },
        "summary": {
            "requested": len(args.datasets),
            "generated": n_generated,
            "missing": n_missing,
            "failed": n_failed,
        },
        "datasets": manifest_entries,
    }
    manifest_path = splits_dir / "splits_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print("-" * 88)
    print(f"Summary: {n_generated}/{len(args.datasets)} GENERATED | {n_missing} MISSING | {n_failed} FAILED")
    print(f"Manifest written to: {manifest_path}")

    if args.strict and (n_missing > 0 or n_failed > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
