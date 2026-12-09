"""Phase 4 (P4.2): DS9 LUMA OOD Evaluation (25,200 ID splits vs. 3,859 held-out OOD samples)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _bootstrap_sys_path() -> Path:
    exp_root = Path(__file__).resolve().parents[2]
    if str(exp_root) not in sys.path:
        sys.path.insert(0, str(exp_root))
    return exp_root


_bootstrap_sys_path()

from src.data.loaders import load_multiview_dataset  # noqa: E402
from src.data.scalers import fit_transform_splits  # noqa: E402
from src.data.splits import load_dataset_splits  # noqa: E402
from src.diagnostics.probes import compute_probe1_evidence_scale  # noqa: E402
from src.evaluation.io_schema import get_run_artifact_paths, save_run_artifacts, validate_run_artifacts  # noqa: E402
from src.evaluation.metrics import compute_conflict_detection, compute_selective_risk_and_aurc  # noqa: E402
from src.models.baselines.posthoc import B4SplitConformal, compute_b5_disagreement  # noqa: E402
from src.utils.env import resolve_environment, set_deterministic  # noqa: E402


EVIDENTIAL_METHODS = ["TMC", "ETMC", "RCML", "DBF", "TMUR"]
DEFAULT_OOD_METHODS = EVIDENTIAL_METHODS + ["B1", "B1-PV", "B2-Concat", "B2-MCD", "B3", "B4", "B5"]


def _load_luma_ood_views(luma_dir: Path) -> tuple[list[np.ndarray], np.ndarray]:
    ood_path = luma_dir / "luma_ood_frozen.npz"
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


def run_luma_ood_eval(
    ctx: Any,
    luma_dir: Path,
    methods: list[str],
    arm: str = "equal_budget",
    smoke_test: bool = False,
    resume: bool = True,
) -> None:
    from src.models.baselines.late_fusion import B1LateFusion, B2ConcatMLP, B2MCDropout, B3DeepEnsemble
    from src.models.baselines.mlp_backbone import MLPConfig
    from src.models.evidential.common import EvidentialConfig
    from src.models.evidential.models import EvidentialTrainer, get_authors_default_config
    datasets_cfg = ctx.configs["datasets"]
    search_cfg = ctx.configs["search_space"]
    prereg_cfg = ctx.configs["preregistration"]
    cov_target = float(prereg_cfg["statistical_plan"]["selective_risk_coverage"])

    ds = load_multiview_dataset("DS9", data_dir=ctx.data_dir, datasets_cfg=datasets_cfg, luma_dir=luma_dir)
    ood_views_raw, _ = _load_luma_ood_views(luma_dir)
    splits_dir = ctx.exp_root / "splits"
    raw_logs_dir = ctx.out_dir / "raw_logs"
    tune_dir = raw_logs_dir / "DS9" / "tuning"

    split_seeds = [int(datasets_cfg["splits"]["split_seeds"][0])] if smoke_test else [int(s) for s in datasets_cfg["splits"]["split_seeds"]]
    train_seeds = [int(datasets_cfg["splits"]["train_seeds"][0])] if smoke_test else [int(s) for s in datasets_cfg["splits"]["train_seeds"]]
    max_epochs = 5 if smoke_test else int(search_cfg["training_defaults"]["max_epochs"])
    patience = 3 if smoke_test else int(search_cfg["training_defaults"]["early_stopping_patience"])
    batch_size = int(search_cfg["training_defaults"]["batch_size"])
    mcd_passes = 5 if smoke_test else int(search_cfg["models"]["baselines_trained"]["B2-MCD"]["stochastic_passes"])

    def _load_best_params(m: str) -> dict[str, Any]:
        key_m = "B1" if m in {"B3", "B1-PV", "B4", "B5"} else m
        p = tune_dir / f"{key_m}_best_params.json"
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                return json.load(fh)["best_params"]
        return {}

    for sp_seed in split_seeds:
        sp = load_dataset_splits(splits_dir, "DS9", seed=sp_seed, expected_y=ds.y)
        tr_raw = [v[sp.train] for v in ds.views]
        vt_raw = [v[sp.val_tune] for v in ds.views]
        vc_raw = [v[sp.val_cal] for v in ds.views]
        te_raw = [v[sp.test] for v in ds.views]
        y_tr, y_vt, y_vc, y_te = ds.y[sp.train], ds.y[sp.val_tune], ds.y[sp.val_cal], ds.y[sp.test]

        scaler_mode = "StandardScaler" if arm == "equal_budget" else "minmax"
        tr_v, eval_v, _ = fit_transform_splits(
            tr_raw,
            {"val_tune": vt_raw, "val_cal": vc_raw, "test_id": te_raw, "ood": ood_views_raw},
            mode=scaler_mode,
        )
        vt_v, vc_v, te_id_v, ood_v = eval_v["val_tune"], eval_v["val_cal"], eval_v["test_id"], eval_v["ood"]
        is_ood = np.concatenate([np.zeros(len(y_te), dtype=bool), np.ones(len(ood_v[0]), dtype=bool)])
        y_dummy = np.concatenate([y_te, np.zeros(len(ood_v[0]), dtype=np.int64)])

        for tr_seed in train_seeds:
            set_deterministic(tr_seed)
            b1_model: B1LateFusion | None = None

            for method in [m for m in DEFAULT_OOD_METHODS if m in methods]:
                if arm == "authors_defaults" and method not in EVIDENTIAL_METHODS:
                    continue
                jp, npzp = get_run_artifact_paths(raw_logs_dir, "DS9", method, arm, sp_seed, tr_seed, "DS9_OOD")
                if resume and jp.exists() and npzp.exists() and not (method == "B1" and any(x in methods for x in ["B1-PV", "B4", "B5"])):
                    try:
                        validate_run_artifacts(jp, npzp)
                        continue
                    except Exception:
                        pass

                t0 = time.perf_counter()
                exp_diag: dict[str, Any] = {}
                if method in EVIDENTIAL_METHODS:
                    if arm == "authors_defaults":
                        ev_cfg = get_authors_default_config(method, "DS9")
                        if smoke_test:
                            ev_cfg = EvidentialConfig(**{**ev_cfg.__dict__, "max_epochs": 5, "patience": 3})
                    else:
                        bp = _load_best_params(method)
                        ev_cfg = EvidentialConfig(
                            arm="equal_budget",
                            hidden_layers=int(bp.get("hidden_layers", 2)),
                            hidden_width=int(bp.get("hidden_width", 128)),
                            dropout=float(bp.get("dropout", 0.2)),
                            lr=float(bp.get("lr", 1e-3)),
                            weight_decay=float(bp.get("weight_decay", 1e-4)),
                            max_epochs=max_epochs,
                            batch_size=batch_size,
                            patience=patience,
                            lambda_weight=float(bp.get("lambda_weight", 0.1)),
                            kl_weight=1.0,
                        )
                    model = EvidentialTrainer(method, ds.n_classes, ev_cfg, seed=tr_seed, device=ctx.device)
                    model.fit(tr_v, y_tr, vt_v, y_vt)
                    pred_id = model.predict(te_id_v)
                    pred_ood = model.predict(ood_v)
                    probs_all = np.concatenate([pred_id.probs, pred_ood.probs], axis=0)
                    unc_all = np.concatenate([pred_id.uncertainty, pred_ood.uncertainty], axis=0)
                    exp_diag["probe_1_ood"] = compute_probe1_evidence_scale(pred_id.view_strengths, pred_ood.view_strengths)
                else:
                    bp = _load_best_params(method)
                    mlp_cfg = MLPConfig(
                        hidden_layers=int(bp.get("hidden_layers", 2)),
                        hidden_width=int(bp.get("hidden_width", 128)),
                        dropout=float(bp.get("dropout", 0.2)),
                        lr=float(bp.get("lr", 1e-3)),
                        weight_decay=float(bp.get("weight_decay", 1e-4)),
                        max_epochs=max_epochs,
                        batch_size=batch_size,
                        patience=patience,
                    )
                    if method == "B1":
                        b1_model = B1LateFusion(ds.n_classes, cfg=mlp_cfg, seed=tr_seed, device=ctx.device).fit(tr_v, y_tr, vt_v, y_vt)
                        o_id, o_ood = b1_model.predict(te_id_v), b1_model.predict(ood_v)
                        probs_all = np.concatenate([o_id.probs, o_ood.probs], axis=0)
                        unc_all = np.concatenate([o_id.uncertainty, o_ood.uncertainty], axis=0)
                    elif method == "B2-Concat":
                        b2c = B2ConcatMLP(ds.n_classes, cfg=mlp_cfg, seed=tr_seed, device=ctx.device).fit(tr_v, y_tr, vt_v, y_vt)
                        o_id, o_ood = b2c.predict(te_id_v), b2c.predict(ood_v)
                        probs_all = np.concatenate([o_id.probs, o_ood.probs], axis=0)
                        unc_all = np.concatenate([o_id.uncertainty, o_ood.uncertainty], axis=0)
                    elif method == "B2-MCD":
                        b2m = B2MCDropout(ds.n_classes, cfg=mlp_cfg, n_passes=mcd_passes, seed=tr_seed, device=ctx.device).fit(tr_v, y_tr, vt_v, y_vt)
                        o_id, o_ood = b2m.predict(te_id_v), b2m.predict(ood_v)
                        probs_all = np.concatenate([o_id.probs, o_ood.probs], axis=0)
                        unc_all = np.concatenate([o_id.uncertainty, o_ood.uncertainty], axis=0)
                    elif method == "B3":
                        n_ens = 2 if smoke_test else int(search_cfg["models"]["baselines_trained"]["B3"]["n_members"])
                        b3 = B3DeepEnsemble(ds.n_classes, cfg=mlp_cfg, n_members=n_ens, seed=tr_seed, device=ctx.device).fit(tr_v, y_tr, vt_v, y_vt)
                        o_id, o_ood = b3.predict(te_id_v), b3.predict(ood_v)
                        probs_all = np.concatenate([o_id.probs, o_ood.probs], axis=0)
                        unc_all = np.concatenate([o_id.uncertainty, o_ood.uncertainty], axis=0)
                    else:
                        if b1_model is None:
                            b1_model = B1LateFusion(ds.n_classes, cfg=mlp_cfg, seed=tr_seed, device=ctx.device).fit(tr_v, y_tr, vt_v, y_vt)
                        if method == "B1-PV":
                            o_id, o_ood = b1_model.predict(te_id_v, per_view_temp=True), b1_model.predict(ood_v, per_view_temp=True)
                            probs_all = np.concatenate([o_id.probs, o_ood.probs], axis=0)
                            unc_all = np.concatenate([o_id.uncertainty, o_ood.uncertainty], axis=0)
                        elif method == "B4":
                            b4 = B4SplitConformal(alpha=float(search_cfg["models"]["baselines_posthoc_on_B1"]["B4"]["alpha"]))
                            b4.calibrate(b1_model.predict(vc_v).probs, y_vc)
                            o_id, o_ood = b1_model.predict(te_id_v), b1_model.predict(ood_v)
                            c_id, c_ood = b4.predict(o_id.probs), b4.predict(o_ood.probs)
                            probs_all = np.concatenate([o_id.probs, o_ood.probs], axis=0)
                            unc_all = np.concatenate([c_id.set_sizes, c_ood.set_sizes], axis=0)
                        else:  # B5
                            o_id, o_ood = b1_model.predict(te_id_v), b1_model.predict(ood_v)
                            d_id, d_ood = compute_b5_disagreement(o_id.view_probs), compute_b5_disagreement(o_ood.view_probs)
                            probs_all = np.concatenate([o_id.probs, o_ood.probs], axis=0)
                            unc_all = np.concatenate([d_id.pairwise_disagreement, d_ood.pairwise_disagreement], axis=0)

                cd = compute_conflict_detection(is_ood, unc_all)
                id_sel = compute_selective_risk_and_aurc(y_te, probs_all[: len(y_te)], unc_all[: len(y_te)], coverage_target=cov_target)
                metrics = {"ood_auroc": cd["auroc"], "ood_fpr95": cd["fpr95"], "id_aurc": id_sel["aurc"], "id_r_80": id_sel["r_80"]}
                save_run_artifacts(
                    raw_logs_dir=raw_logs_dir, dataset="DS9", method=method, arm=arm,
                    split_seed=sp_seed, train_seed=tr_seed, protocol="DS9_OOD",
                    y_true=y_dummy, probs=probs_all, uncertainty=unc_all, is_conflict=is_ood,
                    metrics=metrics, git_commit=ctx.git_commit, runtime_sec=time.perf_counter() - t0,
                    exploratory=exp_diag,
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DS9 LUMA ID vs. 3,859 held-out OOD samples.")
    parser.add_argument("--mode", default="auto", choices=["auto", "kaggle", "colab", "local"])
    parser.add_argument("--luma-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_OOD_METHODS)
    parser.add_argument("--arm", default="equal_budget", choices=["equal_budget", "authors_defaults"])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ctx = resolve_environment(mode=args.mode, seed=42, out_dir_override=args.out_dir)
    luma_dir = Path(args.luma_dir).resolve() if args.luma_dir else ctx.luma_dir
    run_luma_ood_eval(
        ctx=ctx,
        luma_dir=luma_dir,
        methods=args.methods,
        arm=args.arm,
        smoke_test=args.smoke_test,
        resume=not args.no_resume,
    )
    print("Finished DS9 OOD evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
