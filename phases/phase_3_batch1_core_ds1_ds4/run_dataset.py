"""Phase 3/4 Unified Dataset Runner: all 12 methods x 9 runs x Clean + P1-P4 + Liu 2D + Probes 1-3."""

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

from src.data.loaders import load_luma_ood_views, load_multiview_dataset  # noqa: E402
from src.data.scalers import fit_transform_splits  # noqa: E402
from src.data.splits import load_dataset_splits  # noqa: E402
from src.diagnostics.probes import (  # noqa: E402
    compute_probe1_evidence_scale,
    compute_probe2_dempster_spread,
    compute_probe3_fusion_isolation,
)
from src.evaluation.io_schema import get_run_artifact_paths, save_run_artifacts, validate_run_artifacts  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    compute_conflict_detection,
    compute_full_run_metrics,
    compute_selective_risk_and_aurc,
)
from src.models.baselines.posthoc import B4SplitConformal, compute_b5_disagreement  # noqa: E402
from src.protocols.conflict import (  # noqa: E402
    inject_p1_fixed_prototype,
    inject_p2_random_other_class,
    inject_p3_gaussian_noise,
    select_p4_natural_disagreement,
)
from src.protocols.liu_2d import compute_liu_2d_conflict  # noqa: E402
from src.utils.env import resolve_environment, set_deterministic  # noqa: E402

EVIDENTIAL_METHODS = ["TMC", "ETMC", "RCML", "DBF", "TMUR"]
TRAINED_BASELINES = ["B1", "B2-Concat", "B2-MCD", "B3"]
POSTHOC_BASELINES = ["B1-PV", "B4", "B5"]
ALL_METHODS = EVIDENTIAL_METHODS + TRAINED_BASELINES + POSTHOC_BASELINES


def _artifact_exists(
    raw_logs_dir: Path,
    dataset: str,
    method: str,
    arm: str,
    split_seed: int,
    train_seed: int,
    protocol: str,
    rate: float = 0.0,
    sigma: float | None = None,
) -> bool:
    jp, npzp = get_run_artifact_paths(raw_logs_dir, dataset, method, arm, split_seed, train_seed, protocol, rate=rate, sigma=sigma)
    if not (jp.exists() and npzp.exists()):
        return False
    try:
        validate_run_artifacts(jp, npzp)
        return True
    except Exception:
        return False


def _tune_with_optuna(
    method: str,
    train_views: list[np.ndarray],
    train_y: np.ndarray,
    val_tune_views: list[np.ndarray],
    val_tune_y: np.ndarray,
    n_classes: int,
    search_cfg: dict[str, Any],
    n_trials: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
    dataset_id: str,
    device: str,
    tune_cache_path: Path,
    resume: bool = True,
) -> dict[str, Any]:
    """Run 50-trial Optuna TPE tuning strictly on Split 1 (seed=42) val_tune NLL."""
    if resume and tune_cache_path.exists():
        with tune_cache_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    import optuna
    from src.models.baselines.late_fusion import B1LateFusion, B2ConcatMLP, B2MCDropout
    from src.models.baselines.mlp_backbone import MLPConfig
    from src.models.evidential.common import EvidentialConfig
    from src.models.evidential.models import EvidentialTrainer

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = search_cfg["search_space"]
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    curve: list[float] = []
    best_so_far = float("inf")

    def _objective(trial: optuna.Trial) -> float:
        nonlocal best_so_far
        hidden_layers = int(trial.suggest_categorical("hidden_layers", space["hidden_layers"]))
        hidden_width = int(trial.suggest_categorical("hidden_width", space["hidden_width"]))
        dropout_choices = space["mcd_dropout"] if method == "B2-MCD" else space["dropout"]
        dropout = float(trial.suggest_categorical("dropout", dropout_choices))
        lr = float(trial.suggest_float("lr", float(space["lr_log_uniform"][0]), float(space["lr_log_uniform"][1]), log=True))
        wd = float(trial.suggest_float("weight_decay", float(space["weight_decay_log_uniform"][0]), float(space["weight_decay_log_uniform"][1]), log=True))

        if method in EVIDENTIAL_METHODS:
            lam = float(trial.suggest_float("lambda_weight", float(space["evidential_lambda_range"][0]), float(space["evidential_lambda_range"][1]), log=True))
            ev_cfg = EvidentialConfig(
                arm="equal_budget",
                hidden_layers=hidden_layers,
                hidden_width=hidden_width,
                dropout=dropout,
                lr=lr,
                weight_decay=wd,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
                lambda_weight=lam,
                kl_weight=1.0,
            )
            trainer = EvidentialTrainer(method, num_classes=n_classes, cfg=ev_cfg, seed=0, device=device)
            trainer.fit(train_views, train_y, val_tune_views, val_tune_y)
            val_nll = float(trainer.history["best_val_nll"][0])
        else:
            mlp_cfg = MLPConfig(
                hidden_layers=hidden_layers,
                hidden_width=hidden_width,
                dropout=dropout,
                lr=lr,
                weight_decay=wd,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
            )
            if method == "B1":
                m = B1LateFusion(n_classes, cfg=mlp_cfg, seed=0, device=device).fit(train_views, train_y, val_tune_views, val_tune_y)
                probs = m.predict(val_tune_views, per_view_temp=False).probs
            elif method == "B2-Concat":
                m = B2ConcatMLP(n_classes, cfg=mlp_cfg, seed=0, device=device).fit(train_views, train_y, val_tune_views, val_tune_y)
                probs = m.predict(val_tune_views).probs
            elif method == "B2-MCD":
                m = B2MCDropout(n_classes, cfg=mlp_cfg, n_passes=10, seed=0, device=device).fit(train_views, train_y, val_tune_views, val_tune_y)
                probs = m.predict(val_tune_views).probs
            else:
                raise ValueError(f"Unexpected tuned method {method!r}")
            p_true = np.clip(probs[np.arange(len(val_tune_y)), val_tune_y], 1e-12, 1.0)
            val_nll = float(-np.mean(np.log(p_true)))

        best_so_far = min(best_so_far, val_nll)
        curve.append(best_so_far)
        return val_nll

    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    payload = {
        "dataset": dataset_id,
        "method": method,
        "n_trials": n_trials,
        "best_val_tune_nll": float(study.best_value),
        "best_params": dict(study.best_params),
        "expected_validation_curve": curve,
    }
    tune_cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tune_cache_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def _build_conflict_suite(
    test_views: list[np.ndarray],
    test_y: np.ndarray,
    rates: list[float],
    sigma_grid: list[float],
    p4_res: Any,
    seed: int,
) -> list[dict[str, Any]]:
    """Construct Clean + P1-P4 test batches for one split."""
    suite: list[dict[str, Any]] = [
        {
            "protocol": "clean",
            "views": test_views,
            "is_conflict": np.zeros(len(test_y), dtype=bool),
            "rate": 0.0,
            "sigma": None,
        }
    ]
    for r in rates:
        p1 = inject_p1_fixed_prototype(test_views, test_y, rate=r, seed=seed)
        suite.append({"protocol": p1.protocol, "views": p1.views, "is_conflict": p1.is_conflict, "rate": r, "sigma": None})

        p2 = inject_p2_random_other_class(test_views, test_y, rate=r, seed=seed + 1)
        suite.append({"protocol": p2.protocol, "views": p2.views, "is_conflict": p2.is_conflict, "rate": r, "sigma": None})

        for sig in sigma_grid:
            p3 = inject_p3_gaussian_noise(test_views, rate=r, sigma=sig, seed=seed + 2)
            suite.append({"protocol": p3.protocol, "views": p3.views, "is_conflict": p3.is_conflict, "rate": r, "sigma": sig})

    if p4_res is not None and p4_res.qualified:
        suite.append(
            {
                "protocol": "P4_natural_disagreement",
                "views": test_views,
                "is_conflict": p4_res.is_disagreement,
                "rate": p4_res.qualifying_fraction,
                "sigma": None,
            }
        )
    return suite


def _save_ds9_ood_artifact(
    raw_logs_dir: Path,
    method: str,
    arm: str,
    split_seed: int,
    train_seed: int,
    y_id: np.ndarray,
    y_dummy: np.ndarray,
    is_ood: np.ndarray,
    probs_id: np.ndarray,
    probs_ood: np.ndarray,
    unc_id: np.ndarray,
    unc_ood: np.ndarray,
    coverage_target: float,
    git_commit: str,
    runtime_sec: float,
    n_params: int = 0,
    exploratory: dict[str, Any] | None = None,
) -> None:
    """Save DS9 ID-vs-OOD evaluation artifact directly from an already-fitted model."""
    probs_all = np.concatenate([probs_id, probs_ood], axis=0)
    unc_all = np.concatenate([unc_id, unc_ood], axis=0)
    cd = compute_conflict_detection(is_ood, unc_all)
    id_sel = compute_selective_risk_and_aurc(y_id, probs_id, unc_id, coverage_target=coverage_target)
    metrics = {
        "ood_auroc": cd["auroc"],
        "ood_fpr95": cd["fpr95"],
        "id_aurc": id_sel["aurc"],
        "id_r_80": id_sel["r_80"],
    }
    save_run_artifacts(
        raw_logs_dir=raw_logs_dir,
        dataset="DS9",
        method=method,
        arm=arm,
        split_seed=split_seed,
        train_seed=train_seed,
        protocol="DS9_OOD",
        y_true=y_dummy,
        probs=probs_all,
        uncertainty=unc_all,
        is_conflict=is_ood,
        metrics=metrics,
        git_commit=git_commit,
        runtime_sec=runtime_sec,
        n_params=n_params,
        exploratory=exploratory,
    )


def run_dataset_pipeline(
    ds_id: str,
    ctx: Any,
    methods: list[str],
    arms: list[str],
    smoke_test: bool = False,
    resume: bool = True,
    run_probe3: bool = False,
    luma_dir_override: Path | None = None,
    include_luma_ood: bool = True,
) -> None:
    from src.models.baselines.late_fusion import B1LateFusion, B2ConcatMLP, B2MCDropout, B3DeepEnsemble
    from src.models.baselines.mlp_backbone import MLPConfig
    from src.models.evidential.common import EvidentialConfig
    from src.models.evidential.models import EvidentialTrainer, get_authors_default_config
    datasets_cfg = ctx.configs["datasets"]
    search_cfg = ctx.configs["search_space"]
    proto_cfg = ctx.configs["protocols"]
    prereg_cfg = ctx.configs["preregistration"]

    ece_bins = int(prereg_cfg["statistical_plan"]["ece_bins"])
    cov_target = float(prereg_cfg["statistical_plan"]["selective_risk_coverage"])
    split_seeds = [int(datasets_cfg["splits"]["split_seeds"][0])] if smoke_test else [int(s) for s in datasets_cfg["splits"]["split_seeds"]]
    train_seeds = [int(datasets_cfg["splits"]["train_seeds"][0])] if smoke_test else [int(s) for s in datasets_cfg["splits"]["train_seeds"]]

    t_defaults = search_cfg["training_defaults"]
    n_trials = 2 if smoke_test else int(t_defaults["optuna_trials"])
    max_epochs = 5 if smoke_test else int(t_defaults["max_epochs"])
    patience = 3 if smoke_test else int(t_defaults["early_stopping_patience"])
    batch_size = int(t_defaults["batch_size"])
    mcd_passes = 5 if smoke_test else int(search_cfg["models"]["baselines_trained"]["B2-MCD"]["stochastic_passes"])

    rates = [0.30] if smoke_test else [float(r) for r in proto_cfg["corruption_rates"]]
    sigma_grid = [0.5] if smoke_test else [float(s) for s in proto_cfg["protocols"]["P3_gaussian_noise"]["sigma_grid"]]

    luma_dir = luma_dir_override or ctx.luma_dir
    ds = load_multiview_dataset(ds_id, data_dir=ctx.data_dir, datasets_cfg=datasets_cfg, luma_dir=luma_dir)
    ood_views_raw: list[np.ndarray] | None = None
    if ds_id == "DS9" and include_luma_ood:
        ood_root = luma_dir if (luma_dir / "luma_ood_frozen.npz").exists() else ds.source_path.parent
        ood_views_raw, _ = load_luma_ood_views(ood_root)
    splits_dir = ctx.exp_root / "splits"
    raw_logs_dir = ctx.out_dir / "raw_logs"
    tune_dir = raw_logs_dir / ds_id / "tuning"

    print(f"=== Running {ds_id} ({ds.name}) | N={ds.n_samples}, K={ds.n_classes}, V={ds.n_views} | device={ctx.device} | smoke={smoke_test} ===")

    # Step A: Optuna tuning on Split 1 (seed=42) val_tune in equal_budget arm
    tuned_params: dict[str, dict[str, Any]] = {}
    if "equal_budget" in arms:
        sp0 = load_dataset_splits(splits_dir, ds_id, seed=int(datasets_cfg["splits"]["split_seeds"][0]), expected_y=ds.y)
        tr_v0 = [v[sp0.train] for v in ds.views]
        vt_v0 = [v[sp0.val_tune] for v in ds.views]
        tr_s0, eval_s0, _ = fit_transform_splits(tr_v0, {"val_tune": vt_v0}, mode="StandardScaler")

        for m in methods:
            if m in POSTHOC_BASELINES or m == "B3":
                continue
            cache_p = tune_dir / f"{m}_best_params.json"
            print(f"  [Tune] {ds_id} | {m} ({n_trials} Optuna trials on Split 1 val_tune)")
            tuned_params[m] = _tune_with_optuna(
                method=m,
                train_views=tr_s0,
                train_y=ds.y[sp0.train],
                val_tune_views=eval_s0["val_tune"],
                val_tune_y=ds.y[sp0.val_tune],
                n_classes=ds.n_classes,
                search_cfg=search_cfg,
                n_trials=n_trials,
                max_epochs=max_epochs,
                patience=patience,
                batch_size=batch_size,
                dataset_id=ds_id,
                device=ctx.device,
                tune_cache_path=cache_p,
                resume=resume,
            )
        if "B3" in methods and "B1" in tuned_params:
            tuned_params["B3"] = tuned_params["B1"]

    # Step B: Execute 3 split_seeds x 3 train_seeds
    for sp_seed in split_seeds:
        sp = load_dataset_splits(splits_dir, ds_id, seed=sp_seed, expected_y=ds.y)
        raw_train = [v[sp.train] for v in ds.views]
        raw_vt = [v[sp.val_tune] for v in ds.views]
        raw_vc = [v[sp.val_cal] for v in ds.views]
        raw_test = [v[sp.test] for v in ds.views]
        y_tr, y_vt, y_vc, y_te = ds.y[sp.train], ds.y[sp.val_tune], ds.y[sp.val_cal], ds.y[sp.test]

        for arm in arms:
            scaler_mode = "StandardScaler" if arm == "equal_budget" else "minmax"
            split_inputs: dict[str, list[np.ndarray]] = {"val_tune": raw_vt, "val_cal": raw_vc, "test": raw_test}
            if ood_views_raw is not None:
                split_inputs["ood"] = ood_views_raw
            tr_v, eval_v, _ = fit_transform_splits(raw_train, split_inputs, mode=scaler_mode)
            vt_v, vc_v, te_v = eval_v["val_tune"], eval_v["val_cal"], eval_v["test"]
            ood_v = eval_v.get("ood")
            is_ood: np.ndarray | None = None
            y_dummy: np.ndarray | None = None
            if ood_v is not None:
                is_ood = np.concatenate([np.zeros(len(y_te), dtype=bool), np.ones(len(ood_v[0]), dtype=bool)])
                y_dummy = np.concatenate([y_te, np.zeros(len(ood_v[0]), dtype=np.int64)])

            # Unbiased P4 selector (seed=100, independent of B1 seeds 0,1,2)
            p4_cfg = proto_cfg["protocols"]["P4_natural_disagreement"]
            p4_res = select_p4_natural_disagreement(
                tr_v,
                y_tr,
                vt_v,
                y_vt,
                te_v,
                n_classes=ds.n_classes,
                aux_seed=int(p4_cfg["aux_selector_seed"]),
                min_qualifying_fraction=float(p4_cfg["min_qualifying_fraction"]),
                max_epochs=10 if smoke_test else 100,
                device=ctx.device,
            )
            suite = _build_conflict_suite(te_v, y_te, rates=rates, sigma_grid=sigma_grid, p4_res=p4_res, seed=sp_seed)

            for tr_seed in train_seeds:
                set_deterministic(tr_seed)
                b1_model: B1LateFusion | None = None
                tmc_clean_pred = None

                # Run order ensures B1 is trained before B1-PV/B4/B5 and TMC before Probe 3
                ordered_methods = [m for m in ALL_METHODS if m in methods]
                for method in ordered_methods:
                    if arm == "authors_defaults" and method not in EVIDENTIAL_METHODS:
                        continue

                    pending_items = [
                        item
                        for item in suite
                        if not (method == "B2-Concat" and item["protocol"] == "P4_natural_disagreement")
                        and (
                            not resume
                            or not _artifact_exists(
                                raw_logs_dir, ds_id, method, arm, sp_seed, tr_seed,
                                item["protocol"], rate=item["rate"], sigma=item["sigma"]
                            )
                        )
                    ]
                    ood_pending = (
                        ood_v is not None
                        and (
                            not resume
                            or not _artifact_exists(raw_logs_dir, ds_id, method, arm, sp_seed, tr_seed, "DS9_OOD")
                        )
                    )

                    def _has_pending(target_m: str) -> bool:
                        id_pend = any(
                            not (target_m == "B2-Concat" and item["protocol"] == "P4_natural_disagreement")
                            and (
                                not resume
                                or not _artifact_exists(
                                    raw_logs_dir, ds_id, target_m, arm, sp_seed, tr_seed,
                                    item["protocol"], rate=item["rate"], sigma=item["sigma"]
                                )
                            )
                            for item in suite
                        )
                        ood_pend = (
                            ood_v is not None
                            and (
                                not resume
                                or not _artifact_exists(raw_logs_dir, ds_id, target_m, arm, sp_seed, tr_seed, "DS9_OOD")
                            )
                        )
                        return id_pend or ood_pend

                    need_b1_for_posthoc = (
                        method == "B1"
                        and any(m in methods and _has_pending(m) for m in ["B1-PV", "B4", "B5"])
                    )
                    need_tmc_for_probe3 = (
                        method == "TMC"
                        and run_probe3
                        and arm == "equal_budget"
                        and not (resume and (raw_logs_dir / ds_id / f"probe3_split_{sp_seed}_seed_{tr_seed}.json").exists())
                    )
                    if not pending_items and not ood_pending and not need_b1_for_posthoc and not need_tmc_for_probe3:
                        continue

                    t0 = time.perf_counter()
                    n_params = 0
                    clean_strengths = None

                    if method in EVIDENTIAL_METHODS:
                        if arm == "authors_defaults":
                            ev_cfg = get_authors_default_config(method, ds_id)
                            if smoke_test:
                                ev_cfg = EvidentialConfig(**{**ev_cfg.__dict__, "max_epochs": 5, "patience": 3})
                        else:
                            bp = tuned_params[method]["best_params"]
                            ev_cfg = EvidentialConfig(
                                arm="equal_budget",
                                hidden_layers=int(bp["hidden_layers"]),
                                hidden_width=int(bp["hidden_width"]),
                                dropout=float(bp["dropout"]),
                                lr=float(bp["lr"]),
                                weight_decay=float(bp["weight_decay"]),
                                max_epochs=max_epochs,
                                batch_size=batch_size,
                                patience=patience,
                                lambda_weight=float(bp["lambda_weight"]),
                                kl_weight=1.0,
                            )
                        model = EvidentialTrainer(method, ds.n_classes, ev_cfg, seed=tr_seed, device=ctx.device)
                        model.fit(tr_v, y_tr, vt_v, y_vt)
                        n_params = model.n_parameters()
                        clean_pred = model.predict(te_v)
                        clean_strengths = clean_pred.view_strengths
                        if method == "TMC" and arm == "equal_budget":
                            tmc_clean_pred = clean_pred

                        for item in pending_items:
                            pred = clean_pred if item["protocol"] == "clean" else model.predict(item["views"])
                            metrics = compute_full_run_metrics(
                                y_te, pred.probs, pred.uncertainty,
                                is_conflict=item["is_conflict"] if item["protocol"] != "clean" else None,
                                ece_bins=ece_bins, coverage_target=cov_target,
                            )
                            exp_diag: dict[str, Any] = {}
                            if ds.n_views >= 2:
                                liu = compute_liu_2d_conflict(pred.view_beliefs, pred.view_vacuities)
                                exp_diag["liu_2d"] = {
                                    "exploratory": True,
                                    "all": liu.summarize(),
                                    "conflict_only": liu.summarize(item["is_conflict"]),
                                    "clean_only": liu.summarize(~item["is_conflict"]),
                                }
                                exp_diag["probe_1"] = compute_probe1_evidence_scale(clean_strengths, pred.view_strengths)
                                if ds_id != "DS9":
                                    exp_diag["probe_2"] = compute_probe2_dempster_spread(pred.view_beliefs)

                            save_run_artifacts(
                                raw_logs_dir=raw_logs_dir, dataset=ds_id, method=method, arm=arm,
                                split_seed=sp_seed, train_seed=tr_seed, protocol=item["protocol"],
                                y_true=y_te, probs=pred.probs, uncertainty=pred.uncertainty,
                                is_conflict=item["is_conflict"], metrics=metrics,
                                rate=item["rate"], sigma=item["sigma"], git_commit=ctx.git_commit,
                                runtime_sec=time.perf_counter() - t0, n_params=n_params,
                                exploratory=exp_diag,
                            )

                        if ood_pending and ood_v is not None and is_ood is not None and y_dummy is not None:
                            pred_ood = model.predict(ood_v)
                            _save_ds9_ood_artifact(
                                raw_logs_dir=raw_logs_dir, method=method, arm=arm,
                                split_seed=sp_seed, train_seed=tr_seed, y_id=y_te, y_dummy=y_dummy,
                                is_ood=is_ood, probs_id=clean_pred.probs, probs_ood=pred_ood.probs,
                                unc_id=clean_pred.uncertainty, unc_ood=pred_ood.uncertainty,
                                coverage_target=cov_target, git_commit=ctx.git_commit,
                                runtime_sec=time.perf_counter() - t0, n_params=n_params,
                                exploratory={"probe_1_ood": compute_probe1_evidence_scale(clean_pred.view_strengths, pred_ood.view_strengths)},
                            )

                    else:
                        # Baselines (equal_budget arm)
                        bp = tuned_params.get(method, tuned_params.get("B1", {})).get("best_params", {})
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
                            n_params = b1_model.n_parameters()
                            for item in pending_items:
                                out = b1_model.predict(item["views"], per_view_temp=False)
                                metrics = compute_full_run_metrics(
                                    y_te, out.probs, out.uncertainty,
                                    is_conflict=item["is_conflict"] if item["protocol"] != "clean" else None,
                                    ece_bins=ece_bins, coverage_target=cov_target,
                                )
                                save_run_artifacts(
                                    raw_logs_dir=raw_logs_dir, dataset=ds_id, method="B1", arm=arm,
                                    split_seed=sp_seed, train_seed=tr_seed, protocol=item["protocol"],
                                    y_true=y_te, probs=out.probs, uncertainty=out.uncertainty,
                                    is_conflict=item["is_conflict"], metrics=metrics,
                                    rate=item["rate"], sigma=item["sigma"], git_commit=ctx.git_commit,
                                    runtime_sec=time.perf_counter() - t0, n_params=n_params,
                                )
                            if ood_pending and ood_v is not None and is_ood is not None and y_dummy is not None:
                                o_id = b1_model.predict(te_v, per_view_temp=False)
                                o_ood = b1_model.predict(ood_v, per_view_temp=False)
                                _save_ds9_ood_artifact(
                                    raw_logs_dir=raw_logs_dir, method="B1", arm=arm,
                                    split_seed=sp_seed, train_seed=tr_seed, y_id=y_te, y_dummy=y_dummy,
                                    is_ood=is_ood, probs_id=o_id.probs, probs_ood=o_ood.probs,
                                    unc_id=o_id.uncertainty, unc_ood=o_ood.uncertainty,
                                    coverage_target=cov_target, git_commit=ctx.git_commit,
                                    runtime_sec=time.perf_counter() - t0, n_params=n_params,
                                )
                        elif method == "B2-Concat":
                            b2c = B2ConcatMLP(ds.n_classes, cfg=mlp_cfg, seed=tr_seed, device=ctx.device).fit(tr_v, y_tr, vt_v, y_vt)
                            n_params = b2c.n_parameters()
                            for item in pending_items:
                                out = b2c.predict(item["views"])
                                metrics = compute_full_run_metrics(
                                    y_te, out.probs, out.uncertainty,
                                    is_conflict=item["is_conflict"] if item["protocol"] != "clean" else None,
                                    ece_bins=ece_bins, coverage_target=cov_target,
                                )
                                save_run_artifacts(
                                    raw_logs_dir=raw_logs_dir, dataset=ds_id, method="B2-Concat", arm=arm,
                                    split_seed=sp_seed, train_seed=tr_seed, protocol=item["protocol"],
                                    y_true=y_te, probs=out.probs, uncertainty=out.uncertainty,
                                    is_conflict=item["is_conflict"], metrics=metrics,
                                    rate=item["rate"], sigma=item["sigma"], git_commit=ctx.git_commit,
                                    runtime_sec=time.perf_counter() - t0, n_params=n_params,
                                )
                            if ood_pending and ood_v is not None and is_ood is not None and y_dummy is not None:
                                o_id = b2c.predict(te_v)
                                o_ood = b2c.predict(ood_v)
                                _save_ds9_ood_artifact(
                                    raw_logs_dir=raw_logs_dir, method="B2-Concat", arm=arm,
                                    split_seed=sp_seed, train_seed=tr_seed, y_id=y_te, y_dummy=y_dummy,
                                    is_ood=is_ood, probs_id=o_id.probs, probs_ood=o_ood.probs,
                                    unc_id=o_id.uncertainty, unc_ood=o_ood.uncertainty,
                                    coverage_target=cov_target, git_commit=ctx.git_commit,
                                    runtime_sec=time.perf_counter() - t0, n_params=n_params,
                                )
                        elif method == "B2-MCD":
                            b2m = B2MCDropout(ds.n_classes, cfg=mlp_cfg, n_passes=mcd_passes, seed=tr_seed, device=ctx.device).fit(tr_v, y_tr, vt_v, y_vt)
                            for item in pending_items:
                                out = b2m.predict(item["views"])
                                metrics = compute_full_run_metrics(
                                    y_te, out.probs, out.uncertainty,
                                    is_conflict=item["is_conflict"] if item["protocol"] != "clean" else None,
                                    ece_bins=ece_bins, coverage_target=cov_target,
                                )
                                save_run_artifacts(
                                    raw_logs_dir=raw_logs_dir, dataset=ds_id, method="B2-MCD", arm=arm,
                                    split_seed=sp_seed, train_seed=tr_seed, protocol=item["protocol"],
                                    y_true=y_te, probs=out.probs, uncertainty=out.uncertainty,
                                    is_conflict=item["is_conflict"], metrics=metrics,
                                    rate=item["rate"], sigma=item["sigma"], git_commit=ctx.git_commit,
                                    runtime_sec=time.perf_counter() - t0,
                                    extra_arrays={"mutual_information": out.mutual_information},
                                )
                            if ood_pending and ood_v is not None and is_ood is not None and y_dummy is not None:
                                o_id = b2m.predict(te_v)
                                o_ood = b2m.predict(ood_v)
                                _save_ds9_ood_artifact(
                                    raw_logs_dir=raw_logs_dir, method="B2-MCD", arm=arm,
                                    split_seed=sp_seed, train_seed=tr_seed, y_id=y_te, y_dummy=y_dummy,
                                    is_ood=is_ood, probs_id=o_id.probs, probs_ood=o_ood.probs,
                                    unc_id=o_id.uncertainty, unc_ood=o_ood.uncertainty,
                                    coverage_target=cov_target, git_commit=ctx.git_commit,
                                    runtime_sec=time.perf_counter() - t0,
                                )
                        elif method == "B3":
                            n_ens = 2 if smoke_test else int(search_cfg["models"]["baselines_trained"]["B3"]["n_members"])
                            b3 = B3DeepEnsemble(ds.n_classes, cfg=mlp_cfg, n_members=n_ens, seed=tr_seed, device=ctx.device).fit(tr_v, y_tr, vt_v, y_vt)
                            n_params = b3.n_parameters()
                            for item in pending_items:
                                out = b3.predict(item["views"])
                                metrics = compute_full_run_metrics(
                                    y_te, out.probs, out.uncertainty,
                                    is_conflict=item["is_conflict"] if item["protocol"] != "clean" else None,
                                    ece_bins=ece_bins, coverage_target=cov_target,
                                )
                                save_run_artifacts(
                                    raw_logs_dir=raw_logs_dir, dataset=ds_id, method="B3", arm=arm,
                                    split_seed=sp_seed, train_seed=tr_seed, protocol=item["protocol"],
                                    y_true=y_te, probs=out.probs, uncertainty=out.uncertainty,
                                    is_conflict=item["is_conflict"], metrics=metrics,
                                    rate=item["rate"], sigma=item["sigma"], git_commit=ctx.git_commit,
                                    runtime_sec=time.perf_counter() - t0, n_params=n_params,
                                    extra_arrays={"mutual_information": out.mutual_information},
                                )
                            if ood_pending and ood_v is not None and is_ood is not None and y_dummy is not None:
                                o_id = b3.predict(te_v)
                                o_ood = b3.predict(ood_v)
                                _save_ds9_ood_artifact(
                                    raw_logs_dir=raw_logs_dir, method="B3", arm=arm,
                                    split_seed=sp_seed, train_seed=tr_seed, y_id=y_te, y_dummy=y_dummy,
                                    is_ood=is_ood, probs_id=o_id.probs, probs_ood=o_ood.probs,
                                    unc_id=o_id.uncertainty, unc_ood=o_ood.uncertainty,
                                    coverage_target=cov_target, git_commit=ctx.git_commit,
                                    runtime_sec=time.perf_counter() - t0, n_params=n_params,
                                )
                        elif method in POSTHOC_BASELINES:
                            if b1_model is None:
                                b1_model = B1LateFusion(ds.n_classes, cfg=mlp_cfg, seed=tr_seed, device=ctx.device).fit(tr_v, y_tr, vt_v, y_vt)
                            if method == "B1-PV":
                                for item in pending_items:
                                    out = b1_model.predict(item["views"], per_view_temp=True)
                                    metrics = compute_full_run_metrics(
                                        y_te, out.probs, out.uncertainty,
                                        is_conflict=item["is_conflict"] if item["protocol"] != "clean" else None,
                                        ece_bins=ece_bins, coverage_target=cov_target,
                                    )
                                    save_run_artifacts(
                                        raw_logs_dir=raw_logs_dir, dataset=ds_id, method="B1-PV", arm=arm,
                                        split_seed=sp_seed, train_seed=tr_seed, protocol=item["protocol"],
                                        y_true=y_te, probs=out.probs, uncertainty=out.uncertainty,
                                        is_conflict=item["is_conflict"], metrics=metrics,
                                        rate=item["rate"], sigma=item["sigma"], git_commit=ctx.git_commit,
                                        runtime_sec=time.perf_counter() - t0,
                                    )
                                if ood_pending and ood_v is not None and is_ood is not None and y_dummy is not None:
                                    o_id = b1_model.predict(te_v, per_view_temp=True)
                                    o_ood = b1_model.predict(ood_v, per_view_temp=True)
                                    _save_ds9_ood_artifact(
                                        raw_logs_dir=raw_logs_dir, method="B1-PV", arm=arm,
                                        split_seed=sp_seed, train_seed=tr_seed, y_id=y_te, y_dummy=y_dummy,
                                        is_ood=is_ood, probs_id=o_id.probs, probs_ood=o_ood.probs,
                                        unc_id=o_id.uncertainty, unc_ood=o_ood.uncertainty,
                                        coverage_target=cov_target, git_commit=ctx.git_commit,
                                        runtime_sec=time.perf_counter() - t0,
                                    )
                            elif method == "B4":
                                alpha_conf = float(search_cfg["models"]["baselines_posthoc_on_B1"]["B4"]["alpha"])
                                b4 = B4SplitConformal(alpha=alpha_conf)
                                b4.calibrate(b1_model.predict(vc_v, per_view_temp=False).probs, y_vc)
                                for item in pending_items:
                                    out = b1_model.predict(item["views"], per_view_temp=False)
                                    cres = b4.predict(out.probs)
                                    metrics = compute_full_run_metrics(
                                        y_te, out.probs, cres.set_sizes,
                                        is_conflict=item["is_conflict"] if item["protocol"] != "clean" else None,
                                        pred_sets=cres.pred_sets, ece_bins=ece_bins, coverage_target=cov_target,
                                    )
                                    save_run_artifacts(
                                        raw_logs_dir=raw_logs_dir, dataset=ds_id, method="B4", arm=arm,
                                        split_seed=sp_seed, train_seed=tr_seed, protocol=item["protocol"],
                                        y_true=y_te, probs=out.probs, uncertainty=cres.set_sizes,
                                        is_conflict=item["is_conflict"], metrics=metrics,
                                        rate=item["rate"], sigma=item["sigma"], git_commit=ctx.git_commit,
                                        runtime_sec=time.perf_counter() - t0,
                                    )
                                if ood_pending and ood_v is not None and is_ood is not None and y_dummy is not None:
                                    o_id = b1_model.predict(te_v, per_view_temp=False)
                                    o_ood = b1_model.predict(ood_v, per_view_temp=False)
                                    c_id, c_ood = b4.predict(o_id.probs), b4.predict(o_ood.probs)
                                    _save_ds9_ood_artifact(
                                        raw_logs_dir=raw_logs_dir, method="B4", arm=arm,
                                        split_seed=sp_seed, train_seed=tr_seed, y_id=y_te, y_dummy=y_dummy,
                                        is_ood=is_ood, probs_id=o_id.probs, probs_ood=o_ood.probs,
                                        unc_id=c_id.set_sizes, unc_ood=c_ood.set_sizes,
                                        coverage_target=cov_target, git_commit=ctx.git_commit,
                                        runtime_sec=time.perf_counter() - t0,
                                    )
                            elif method == "B5":
                                for item in pending_items:
                                    out = b1_model.predict(item["views"], per_view_temp=False)
                                    dis = compute_b5_disagreement(out.view_probs)
                                    metrics = compute_full_run_metrics(
                                        y_te, out.probs, dis.pairwise_disagreement,
                                        is_conflict=item["is_conflict"] if item["protocol"] != "clean" else None,
                                        ece_bins=ece_bins, coverage_target=cov_target,
                                    )
                                    metrics["auroc_jsd"] = compute_full_run_metrics(
                                        y_te, out.probs, dis.mean_pairwise_jsd,
                                        is_conflict=item["is_conflict"] if item["protocol"] != "clean" else None,
                                        ece_bins=ece_bins, coverage_target=cov_target,
                                    ).get("auroc", float("nan"))
                                    save_run_artifacts(
                                        raw_logs_dir=raw_logs_dir, dataset=ds_id, method="B5", arm=arm,
                                        split_seed=sp_seed, train_seed=tr_seed, protocol=item["protocol"],
                                        y_true=y_te, probs=out.probs, uncertainty=dis.pairwise_disagreement,
                                        is_conflict=item["is_conflict"], metrics=metrics,
                                        rate=item["rate"], sigma=item["sigma"], git_commit=ctx.git_commit,
                                        runtime_sec=time.perf_counter() - t0,
                                        extra_arrays={"jsd_pairwise": dis.mean_pairwise_jsd, "jsd_multiview": dis.multiview_jsd},
                                    )
                                if ood_pending and ood_v is not None and is_ood is not None and y_dummy is not None:
                                    o_id = b1_model.predict(te_v, per_view_temp=False)
                                    o_ood = b1_model.predict(ood_v, per_view_temp=False)
                                    d_id, d_ood = compute_b5_disagreement(o_id.view_probs), compute_b5_disagreement(o_ood.view_probs)
                                    _save_ds9_ood_artifact(
                                        raw_logs_dir=raw_logs_dir, method="B5", arm=arm,
                                        split_seed=sp_seed, train_seed=tr_seed, y_id=y_te, y_dummy=y_dummy,
                                        is_ood=is_ood, probs_id=o_id.probs, probs_ood=o_ood.probs,
                                        unc_id=d_id.pairwise_disagreement, unc_ood=d_ood.pairwise_disagreement,
                                        coverage_target=cov_target, git_commit=ctx.git_commit,
                                        runtime_sec=time.perf_counter() - t0,
                                    )

                # Optional exploratory Probe 3 (DS1 / DS3) using fixed TMC & B1 heads
                if run_probe3 and arm == "equal_budget" and tmc_clean_pred is not None and b1_model is not None:
                    b1_clean = b1_model.predict(te_v, per_view_temp=False)
                    p3_out = compute_probe3_fusion_isolation(
                        tmc_clean_pred.view_alphas,
                        b1_clean.view_probs,
                        y_te,
                        view_counts=tuple(proto_cfg["exploratory_diagnostics"]["probe_3_fusion_isolation"]["view_sweep"]),
                        ece_bins=ece_bins,
                    )
                    p3_path = raw_logs_dir / ds_id / f"probe3_split_{sp_seed}_seed_{tr_seed}.json"
                    p3_path.parent.mkdir(parents=True, exist_ok=True)
                    with p3_path.open("w", encoding="utf-8") as fh:
                        json.dump(p3_out, fh, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified dataset execution driver across all 12 methods.")
    parser.add_argument("--mode", default="auto", choices=["auto", "kaggle", "colab", "local"])
    parser.add_argument("--dataset", required=True, help="Target dataset ID (DS1..DS9).")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--luma-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--arms", nargs="+", default=["equal_budget", "authors_defaults"])
    parser.add_argument("--smoke-test", action="store_true", help="Fast 1x1 verification run.")
    parser.add_argument("--no-resume", action="store_true", help="Re-run even if valid outputs already exist.")
    parser.add_argument("--run-probe3", action="store_true", help="Run exploratory Probe 3 (DS1 / DS3 only).")
    parser.add_argument("--no-luma-ood", action="store_true", help="Skip inline DS9_OOD evaluation when running DS9.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ctx = resolve_environment(mode=args.mode, seed=42, data_dir_override=args.data_dir, out_dir_override=args.out_dir)
    luma_dir = Path(args.luma_dir).resolve() if args.luma_dir else None
    run_dataset_pipeline(
        ds_id=args.dataset,
        ctx=ctx,
        methods=args.methods,
        arms=args.arms,
        smoke_test=args.smoke_test,
        resume=not args.no_resume,
        run_probe3=args.run_probe3,
        luma_dir_override=luma_dir,
        include_luma_ood=not args.no_luma_ood,
    )
    print(f"Finished {args.dataset}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
