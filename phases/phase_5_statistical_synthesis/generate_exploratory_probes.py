"""Phase 5 (P5.3): Aggregate exploratory Stage 4 probes (Probes 1-4) and Liu 2D diagnostics.

Every output generated here is explicitly tagged exploratory=True and pooled_in_confirmatory=False.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _bootstrap_sys_path() -> Path:
    exp_root = Path(__file__).resolve().parents[2]
    if str(exp_root) not in sys.path:
        sys.path.insert(0, str(exp_root))
    return exp_root


_bootstrap_sys_path()

from src.utils.env import resolve_environment  # noqa: E402


def collect_exploratory_diagnostics(raw_dir: Path) -> dict[str, Any]:
    """Collect exploratory Liu 2D and Probe 1-4 summaries from validated run JSONs."""
    records: list[dict[str, Any]] = []
    for jp in sorted(raw_dir.rglob("*.json")):
        if (
            jp.name.startswith("phase0_")
            or jp.name.endswith("_manifest.json")
            or jp.name.endswith("_best_params.json")
            or jp.parent.name == "tuning"
        ):
            continue
        with jp.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        exp_payload = data.get("exploratory") or {}
        if exp_payload:
            records.append(
                {
                    "exploratory": True,
                    "pooled_in_confirmatory": False,
                    "dataset": data.get("dataset"),
                    "method": data.get("method"),
                    "arm": data.get("arm"),
                    "split_seed": data.get("split_seed"),
                    "train_seed": data.get("train_seed"),
                    "protocol": data.get("protocol"),
                    "rate": data.get("rate"),
                    "sigma": data.get("sigma"),
                    "diagnostics": exp_payload,
                }
            )

    return {
        "exploratory": True,
        "pooled_in_confirmatory": False,
        "n_records": len(records),
        "records": records,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export exploratory Liu 2D and Stage 4 Probe summaries.")
    parser.add_argument("--mode", default="auto", choices=["auto", "kaggle", "colab", "local"])
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--out-json", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ctx = resolve_environment(mode=args.mode, seed=42)
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else (ctx.out_dir / "raw_logs")
    out_json = Path(args.out_json).resolve() if args.out_json else (ctx.out_dir / "tables" / "exploratory_diagnostics.json")

    payload = collect_exploratory_diagnostics(raw_dir)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Exploratory diagnostics ({payload['n_records']} records) written to: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
