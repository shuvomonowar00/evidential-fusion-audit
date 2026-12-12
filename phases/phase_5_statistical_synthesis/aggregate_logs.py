"""Phase 5 (P5.1): Merge teammates' JSON + .npz logs and verify zero missing cells."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


def _bootstrap_sys_path() -> Path:
    exp_root = Path(__file__).resolve().parents[2]
    if str(exp_root) not in sys.path:
        sys.path.insert(0, str(exp_root))
    return exp_root


_bootstrap_sys_path()

from src.evaluation.io_schema import validate_run_artifacts  # noqa: E402
from src.utils.env import resolve_environment  # noqa: E402


def aggregate_raw_logs(raw_dir: Path, out_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate every JSON + .npz pair under raw_dir and export a unified run table."""
    json_files = sorted(raw_dir.rglob("*.json"))
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for jp in json_files:
        if (
            jp.name.startswith("phase0_")
            or jp.name.endswith("_manifest.json")
            or jp.name.endswith("_best_params.json")
            or jp.name.startswith("probe3_")
            or jp.name.startswith("probe4_")
            or jp.parent.name == "tuning"
        ):
            continue
        npz_path = jp.with_suffix(".npz")
        try:
            summary = validate_run_artifacts(jp, npz_path)
        except Exception as exc:
            errors.append({"json": str(jp), "error": f"{type(exc).__name__}: {exc}"})
            continue

        row: dict[str, Any] = {
            "dataset": summary["dataset"],
            "method": summary["method"],
            "arm": summary["arm"],
            "split_seed": int(summary["split_seed"]),
            "train_seed": int(summary["train_seed"]),
            "protocol": summary["protocol"],
            "rate": float(summary["rate"]),
            "sigma": summary["sigma"],
            "git_commit": summary["git_commit"],
            "runtime_sec": float(summary["runtime_sec"]),
            "n_params": int(summary.get("n_params", 0)),
            "n_samples": int(summary.get("n_samples", 0)),
            "json_path": str(jp),
            "npz_path": str(npz_path),
        }
        for mk, mv in summary["metrics"].items():
            row[f"metric_{mk}"] = float(mv)
        rows.append(row)

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "aggregated_runs.csv"
    df.to_csv(csv_path, index=False)

    report = {
        "raw_dir": str(raw_dir),
        "n_valid_runs": int(len(df)),
        "n_invalid_runs": int(len(errors)),
        "datasets_present": sorted(df["dataset"].unique().tolist()) if not df.empty else [],
        "methods_present": sorted(df["method"].unique().tolist()) if not df.empty else [],
        "protocols_present": sorted(df["protocol"].unique().tolist()) if not df.empty else [],
        "errors": errors,
        "aggregated_csv": str(csv_path),
    }
    report_path = out_dir / "aggregation_completeness_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return df, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge and validate all raw JSON + .npz logs.")
    parser.add_argument("--mode", default="auto", choices=["auto", "kaggle", "colab", "local"])
    parser.add_argument("--raw-dir", default=None, help="Directory containing raw_logs/.")
    parser.add_argument("--out-dir", default=None, help="Output directory for aggregated tables.")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any log fails schema check.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ctx = resolve_environment(mode=args.mode, seed=42)
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else (ctx.out_dir / "raw_logs")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (ctx.out_dir / "tables")

    _, report = aggregate_raw_logs(raw_dir=raw_dir, out_dir=out_dir)
    print(f"Validated runs: {report['n_valid_runs']} | Errors: {report['n_invalid_runs']}")
    print(f"Datasets: {report['datasets_present']}")
    print(f"Aggregated CSV: {report['aggregated_csv']}")

    if args.strict and (report["n_invalid_runs"] > 0 or report["n_valid_runs"] == 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
