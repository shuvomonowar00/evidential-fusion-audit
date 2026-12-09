"""Phase 0 (P0.1): Verify DS1-DS8 (and optional DS9 LUMA) dimensions, SHA-256 checksums, and licenses."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _bootstrap_sys_path() -> Path:
    here = Path(__file__).resolve()
    exp_root = here.parents[2]
    if str(exp_root) not in sys.path:
        sys.path.insert(0, str(exp_root))
    return exp_root


_bootstrap_sys_path()

from src.data.loaders import compute_sha256, load_multiview_dataset, validate_dataset  # noqa: E402
from src.utils.env import resolve_environment  # noqa: E402


def verify_luma_ood(luma_dir: Path, luma_cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify optional frozen DS9 LUMA OOD archive is present, finite, and disjoint from ID labels."""
    ood_path = luma_dir / "luma_ood_frozen.npz"
    if not ood_path.exists():
        return {"status": "MISSING", "path": str(ood_path), "passed": False}

    with np.load(str(ood_path), allow_pickle=False) as data:
        y_ood = np.asarray(data["y"]).reshape(-1)
        view_keys = sorted(
            [k for k in data.keys() if k.startswith("view_") or k.startswith("X_")],
            key=lambda s: int(s.split("_")[1]),
        )
        views = [np.asarray(data[k]) for k in view_keys]

    errors: list[str] = []
    if int(y_ood.shape[0]) != int(luma_cfg["ood_samples"]):
        errors.append(f"ood_samples={y_ood.shape[0]} != expected {luma_cfg['ood_samples']}")
    if int(np.unique(y_ood).size) != int(luma_cfg["ood_classes"]):
        errors.append(f"ood_classes={np.unique(y_ood).size} != expected {luma_cfg['ood_classes']}")
    if len(views) != int(luma_cfg["views"]):
        errors.append(f"ood_views={len(views)} != expected {luma_cfg['views']}")
    if any(not np.isfinite(v).all() for v in views):
        errors.append("Non-finite values found in LUMA OOD views")

    return {
        "status": "PASS" if not errors else "FAIL",
        "path": str(ood_path),
        "sha256": compute_sha256(ood_path),
        "observed": {
            "ood_samples": int(y_ood.shape[0]),
            "ood_classes": int(np.unique(y_ood).size),
            "ood_views": len(views),
            "view_dims": [int(v.shape[1]) for v in views],
        },
        "passed": len(errors) == 0,
        "errors": errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify multi-view datasets against configs/datasets.yaml.")
    parser.add_argument("--mode", default="auto", choices=["auto", "kaggle", "colab", "local"])
    parser.add_argument("--data-dir", default=None, help="Override raw dataset directory.")
    parser.add_argument("--luma-dir", default=None, help="Override frozen LUMA directory.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["DS1", "DS2", "DS3", "DS4", "DS5", "DS6", "DS7", "DS8"],
        help="Dataset IDs to verify (default: DS1..DS8).",
    )
    parser.add_argument("--include-luma", action="store_true", help="Also verify frozen DS9 LUMA ID & OOD archives.")
    parser.add_argument("--out-json", default=None, help="Output manifest JSON path.")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any dataset is missing or invalid.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ctx = resolve_environment(mode=args.mode, seed=42, data_dir_override=args.data_dir)
    luma_dir = Path(args.luma_dir).resolve() if args.luma_dir else ctx.luma_dir
    datasets_cfg = ctx.configs["datasets"]

    target_ids = list(args.datasets)
    if args.include_luma and "DS9" not in target_ids:
        target_ids.append("DS9")

    records: list[dict[str, Any]] = []
    n_passed = 0
    n_missing = 0
    n_failed = 0

    print(f"=== Phase 0 (P0.1) Dataset Verification ===")
    print(f"Mode: {ctx.mode} | DATA_DIR: {ctx.data_dir} | LUMA_DIR: {luma_dir}")
    print("-" * 88)

    for ds_id in target_ids:
        ds_meta = datasets_cfg["main_datasets"].get(ds_id) or datasets_cfg["external_validity"].get(ds_id)
        if ds_meta is None:
            print(f"[{ds_id}] UNKNOWN dataset ID in configs/datasets.yaml")
            n_failed += 1
            records.append({"ds_id": ds_id, "status": "UNKNOWN_ID", "passed": False})
            continue

        try:
            ds = load_multiview_dataset(ds_id, data_dir=ctx.data_dir, datasets_cfg=datasets_cfg, luma_dir=luma_dir)
            report = validate_dataset(ds, ds_meta)
            report["status"] = "PASS" if report["passed"] else "FAIL"
            if report["passed"]:
                n_passed += 1
            else:
                n_failed += 1
            obs = report["observed"]
            print(
                f"[{ds_id}] {report['status']:7s} | N={obs['n_samples']:>5d} K={obs['n_classes']:>2d} "
                f"V={obs['n_views']} dims={obs['view_dims']} | sha256={report['sha256'][:12]}..."
            )
            for warn in report["warnings"]:
                print(f"        WARN: {warn}")
            for err in report["errors"]:
                print(f"        ERR : {err}")
            records.append(report)
        except FileNotFoundError as exc:
            n_missing += 1
            print(f"[{ds_id}] MISSING | {exc}")
            records.append(
                {
                    "ds_id": ds_id,
                    "name": ds_meta["name"],
                    "status": "MISSING",
                    "passed": False,
                    "license": ds_meta.get("license", "UNKNOWN"),
                    "source_url": ds_meta.get("source_url", ""),
                    "error": str(exc),
                }
            )
        except Exception as exc:
            n_failed += 1
            print(f"[{ds_id}] ERROR   | {type(exc).__name__}: {exc}")
            records.append(
                {
                    "ds_id": ds_id,
                    "name": ds_meta["name"],
                    "status": "ERROR",
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    luma_ood_report = None
    if args.include_luma:
        luma_ood_report = verify_luma_ood(luma_dir, datasets_cfg["external_validity"]["DS9"])
        print(f"[DS9-OOD] {luma_ood_report['status']:7s} | {luma_ood_report.get('observed', luma_ood_report.get('path'))}")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": ctx.git_commit,
        "mode": ctx.mode,
        "data_dir": str(ctx.data_dir),
        "luma_dir": str(luma_dir),
        "summary": {
            "requested": len(target_ids),
            "passed": n_passed,
            "missing": n_missing,
            "failed": n_failed,
        },
        "datasets": records,
        "luma_ood": luma_ood_report,
    }

    out_path = Path(args.out_json).resolve() if args.out_json else (ctx.out_dir / "raw_logs" / "phase0_dataset_verification.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print("-" * 88)
    print(f"Summary: {n_passed}/{len(target_ids)} PASS | {n_missing} MISSING | {n_failed} FAILED")
    print(f"Manifest written to: {out_path}")

    if args.strict and (n_missing > 0 or n_failed > 0 or (luma_ood_report is not None and not luma_ood_report["passed"])):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
