"""Phase 5 (P5.2): Pre-registered Friedman + Holm-Wilcoxon, bootstrap CIs, Kendall tau & DS9 OOD."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _bootstrap_sys_path() -> Path:
    exp_root = Path(__file__).resolve().parents[2]
    if str(exp_root) not in sys.path:
        sys.path.insert(0, str(exp_root))
    return exp_root


_bootstrap_sys_path()

from src.evaluation.stats import evaluate_protocol_ranking_sensitivity, run_demsar_comparison  # noqa: E402
from src.utils.env import resolve_environment  # noqa: E402


def _parse_pairs(raw_pairs: list[Any]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    for item in raw_pairs:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            parsed.append((str(item[0]), str(item[1])))
        elif isinstance(item, str) and "_vs_" in item:
            a, b = item.split("_vs_", 1)
            parsed.append((a.strip(), b.strip()))
        else:
            raise ValueError(f"Unrecognized Holm pair specification: {item!r}")
    return parsed


def run_confirmatory_synthesis(
    df: pd.DataFrame,
    prereg_cfg: dict[str, Any],
    arm: str = "equal_budget",
    allow_unfrozen_dry_run: bool = False,
) -> dict[str, Any]:
    """Execute pre-registered confirmatory tests on DS1-DS8 and report DS9 LUMA separately."""
    status = str(prereg_cfg.get("status", "UNKNOWN"))
    if status != "FROZEN" and not allow_unfrozen_dry_run:
        raise RuntimeError(
            f"Refusing confirmatory inference while preregistration status={status!r}. "
            "Complete P0.4 mentor freeze first (or pass --allow-unfrozen-dry-run on synthetic data)."
        )

    plan = prereg_cfg["statistical_plan"]
    alpha = float(plan["alpha"])
    max_pairs = int(plan["holm_max_pairs_per_rq"])
    min_ds = int(plan["minimum_statistical_fallback"])
    ext_ds = str(plan["external_validity_dataset"])
    holm_cfg = prereg_cfg["preregistered_holm_pairs"]

    sub = df[df["arm"] == arm].copy() if "arm" in df.columns else df.copy()
    main_df = sub[sub["dataset"] != ext_ds].copy()
    ext_df = sub[sub["dataset"] == ext_ds].copy()

    results: dict[str, Any] = {
        "preregistration_status": status,
        "arm": arm,
        "alpha": alpha,
        "confirmatory_tests": {},
        "rq3_protocol_sensitivity": {},
        "external_validity_ds9": {},
    }

    def _pivot_rq(protocol_filter: str, metric_col: str) -> tuple[list[str], list[str], np.ndarray]:
        rdf = main_df[main_df["protocol"] == protocol_filter]
        grouped = rdf.groupby(["dataset", "method"], as_index=False)[metric_col].mean()
        piv = grouped.pivot(index="dataset", columns="method", values=metric_col).dropna(axis=0, how="any")
        return piv.index.tolist(), piv.columns.tolist(), piv.to_numpy(dtype=np.float64)

    # RQ1 Clean (lower NLL / ECE / Brier / AURC is better)
    rq1_pairs = _parse_pairs(holm_cfg.get("RQ1_clean", []))
    if rq1_pairs and "metric_nll" in main_df.columns:
        ds_ids, methods, mat = _pivot_rq("clean", "metric_nll")
        results["confirmatory_tests"]["RQ1_clean_nll"] = run_demsar_comparison(
            ds_ids, methods, mat, rq1_pairs, higher_is_better=False, alpha=alpha, max_pairs=max_pairs, min_datasets=min_ds
        )

    # RQ2 Conflict Detection (higher AUROC is better)
    rq2_pairs = _parse_pairs(holm_cfg.get("RQ2_conflict", []))
    for proto in ["P1_fixed_prototype", "P2_random_other_class", "P3_gaussian_noise", "P4_natural_disagreement"]:
        if rq2_pairs and "metric_auroc" in main_df.columns and (main_df["protocol"] == proto).any():
            ds_ids, methods, mat = _pivot_rq(proto, "metric_auroc")
            if len(ds_ids) >= min_ds:
                results["confirmatory_tests"][f"RQ2_{proto}_auroc"] = run_demsar_comparison(
                    ds_ids, methods, mat, rq2_pairs, higher_is_better=True, alpha=alpha, max_pairs=max_pairs, min_datasets=min_ds
                )

    # RQ3 Protocol Sensitivity (P1 vs P2 ranking across main datasets)
    if (
        "metric_auroc" in main_df.columns
        and (main_df["protocol"] == "P1_fixed_prototype").any()
        and (main_df["protocol"] == "P2_random_other_class").any()
    ):
        p1_mean = main_df[main_df["protocol"] == "P1_fixed_prototype"].groupby("method")["metric_auroc"].mean()
        p2_mean = main_df[main_df["protocol"] == "P2_random_other_class"].groupby("method")["metric_auroc"].mean()
        common_methods = sorted(set(p1_mean.index) & set(p2_mean.index))
        if len(common_methods) >= 3:
            results["rq3_protocol_sensitivity"]["P1_vs_P2_mean_auroc"] = evaluate_protocol_ranking_sensitivity(
                common_methods,
                p1_mean.loc[common_methods].to_numpy(),
                p2_mean.loc[common_methods].to_numpy(),
            )

    # RQ4 Selective Risk R_80 under conflict (lower is better)
    rq4_pairs = _parse_pairs(holm_cfg.get("RQ4_risk_80", []))
    if rq4_pairs and "metric_r_80" in main_df.columns and (main_df["protocol"] == "P2_random_other_class").any():
        ds_ids, methods, mat = _pivot_rq("P2_random_other_class", "metric_r_80")
        if len(ds_ids) >= min_ds:
            results["confirmatory_tests"]["RQ4_P2_r80"] = run_demsar_comparison(
                ds_ids, methods, mat, rq4_pairs, higher_is_better=False, alpha=alpha, max_pairs=max_pairs, min_datasets=min_ds
            )

    # Separate External Validity Report for DS9 LUMA (never pooled into DS1-DS8 Wilcoxon)
    if not ext_df.empty:
        metric_cols = [c for c in ext_df.columns if c.startswith("metric_")]
        ds9_summary = (
            ext_df.groupby(["protocol", "method"], as_index=False)[metric_cols]
            .mean()
            .to_dict(orient="records")
        )
        results["external_validity_ds9"] = {"dataset": ext_ds, "pooled_in_wilcoxon": False, "records": ds9_summary}

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 5 pre-registered statistical inference.")
    parser.add_argument("--mode", default="auto", choices=["auto", "kaggle", "colab", "local"])
    parser.add_argument("--aggregated-csv", default=None, help="Path to aggregated_runs.csv.")
    parser.add_argument("--out-json", default=None, help="Output confirmatory statistics JSON path.")
    parser.add_argument("--arm", default="equal_budget")
    parser.add_argument(
        "--allow-unfrozen-dry-run",
        action="store_true",
        help="Allow execution on synthetic/test data before preregistration.yaml is FROZEN.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ctx = resolve_environment(mode=args.mode, seed=42)
    csv_path = Path(args.aggregated_csv).resolve() if args.aggregated_csv else (ctx.out_dir / "tables" / "aggregated_runs.csv")
    out_json = Path(args.out_json).resolve() if args.out_json else (ctx.out_dir / "tables" / "confirmatory_stats.json")

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing aggregated CSV: {csv_path}. Run aggregate_logs.py first.")

    df = pd.read_csv(csv_path)
    report = run_confirmatory_synthesis(
        df=df,
        prereg_cfg=ctx.configs["preregistration"],
        arm=args.arm,
        allow_unfrozen_dry_run=args.allow_unfrozen_dry_run,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Confirmatory synthesis written to: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
