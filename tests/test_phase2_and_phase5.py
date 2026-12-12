"""Unit & CLI integration tests for Phase 2 core modules (P2.1-P2.3) and Phase 5 synthesis."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

HAS_TORCH = importlib.util.find_spec("torch") is not None

from src.data.scalers import fit_transform_splits  # noqa: E402
from src.diagnostics.probes import (  # noqa: E402
    compute_probe1_evidence_scale,
    compute_probe2_dempster_spread,
    compute_probe3_fusion_isolation,
    subsample_train_indices,
)
from src.evaluation.io_schema import save_run_artifacts, validate_run_artifacts  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    compute_conformal_stats,
    compute_conflict_detection,
    compute_full_run_metrics,
    compute_selective_risk_and_aurc,
)
from src.evaluation.stats import holm_bonferroni, paired_bootstrap_ci, run_demsar_comparison  # noqa: E402
from src.models.baselines.posthoc import B4SplitConformal, compute_b5_disagreement  # noqa: E402
from src.protocols.conflict import (  # noqa: E402
    inject_p1_fixed_prototype,
    inject_p2_random_other_class,
    inject_p3_gaussian_noise,
    select_p4_natural_disagreement,
)
from src.protocols.liu_2d import compute_liu_2d_conflict  # noqa: E402


def _make_synthetic_multiview(
    n_per_split: tuple[int, int, int, int] = (120, 30, 30, 60),
    k: int = 3,
    v: int = 3,
    d: int = 8,
    seed: int = 7,
):
    rng = np.random.default_rng(seed)

    def _gen(n: int):
        y = np.arange(n, dtype=np.int64) % k
        views = []
        for _ in range(v):
            centers = rng.normal(scale=2.0, size=(k, d))
            x = centers[y] + rng.normal(scale=0.5, size=(n, d))
            views.append(x.astype(np.float32))
        return views, y

    tr_v, tr_y = _gen(n_per_split[0])
    vt_v, vt_y = _gen(n_per_split[1])
    vc_v, vc_y = _gen(n_per_split[2])
    te_v, te_y = _gen(n_per_split[3])
    return (tr_v, tr_y), (vt_v, vt_y), (vc_v, vc_y), (te_v, te_y)


class TestPhase2AndPhase5(unittest.TestCase):
    def test_train_only_scaler_zero_leakage_and_zero_variance(self) -> None:
        rng = np.random.default_rng(1)
        tr = [rng.normal(size=(50, 4)).astype(np.float32)]
        tr[0][:, 0] = 5.0  # zero-variance column
        va = [rng.normal(loc=1000.0, scale=500.0, size=(20, 4)).astype(np.float32)]
        te = [rng.normal(loc=-1000.0, scale=500.0, size=(20, 4)).astype(np.float32)]

        tr_s, eval_s, scalers = fit_transform_splits(tr, {"val": va, "test": te}, mode="StandardScaler")
        self.assertTrue(np.isfinite(tr_s[0]).all())
        self.assertTrue(np.isfinite(eval_s["test"][0]).all())
        self.assertAlmostEqual(float(scalers[0].scale[0]), 1.0, places=6)
        self.assertLess(abs(float(scalers[0].offset[1])), 1.0)

        tr_mm, eval_mm, _ = fit_transform_splits(tr, {"test": te}, mode="minmax")
        self.assertGreaterEqual(float(tr_mm[0][:, 1:].min()), -1e-6)
        self.assertLessEqual(float(tr_mm[0][:, 1:].max()), 1.0 + 1e-6)
        self.assertTrue(np.isfinite(eval_mm["test"][0]).all())

    def test_conflict_protocols_p1_p2_p3_and_liu2d(self) -> None:
        (tr_v, tr_y), (vt_v, vt_y), _, (te_v, te_y) = _make_synthetic_multiview()

        p1 = inject_p1_fixed_prototype(te_v, te_y, rate=0.30, seed=42)
        self.assertEqual(int(p1.is_conflict.sum()), 18)
        for i in np.flatnonzero(p1.is_conflict):
            v_star = int(p1.corrupted_view[i])
            expected_proto = p1.meta["prototype_indices"][(int(te_y[i]) + 1) % 3]
            np.testing.assert_allclose(p1.views[v_star][i], te_v[v_star][expected_proto])

        p2 = inject_p2_random_other_class(te_v, te_y, rate=0.50, seed=42)
        self.assertEqual(int(p2.is_conflict.sum()), 30)

        p3 = inject_p3_gaussian_noise(te_v, rate=0.10, sigma=0.5, seed=42)
        self.assertEqual(int(p3.is_conflict.sum()), 6)

        with self.assertRaises(ValueError):
            select_p4_natural_disagreement(tr_v, tr_y, vt_v, vt_y, te_v, n_classes=3, aux_seed=0, max_epochs=2)

        b_agree = [np.array([[0.9, 0.05, 0.0]], dtype=np.float64), np.array([[0.9, 0.05, 0.0]], dtype=np.float64)]
        b_oppose = [np.array([[0.9, 0.0, 0.0]], dtype=np.float64), np.array([[0.0, 0.9, 0.0]], dtype=np.float64)]
        liu_ok = compute_liu_2d_conflict(b_agree)
        liu_bad = compute_liu_2d_conflict(b_oppose)
        self.assertLess(float(liu_ok.difbetp_mean[0]), 0.05)
        self.assertGreater(float(liu_bad.m_empty_mean[0]), 0.80)
        self.assertGreater(float(liu_bad.difbetp_mean[0]), 0.85)

    def test_posthoc_b4_b5_and_metrics(self) -> None:
        rng = np.random.default_rng(17)
        vc_y = np.arange(30, dtype=np.int64) % 3
        vc_probs = rng.dirichlet(np.ones(3) * 2.0, size=30)
        te_y = np.arange(60, dtype=np.int64) % 3
        te_view_probs = [rng.dirichlet(np.ones(3) * 2.0, size=60) for _ in range(3)]
        te_probs = np.mean(te_view_probs, axis=0)

        b4 = B4SplitConformal(alpha=0.10)
        b4.calibrate(vc_probs, vc_y)
        c_res = b4.predict(te_probs)
        c_stats = compute_conformal_stats(te_y, c_res.pred_sets)
        self.assertGreaterEqual(c_stats["empirical_coverage"], 0.0)
        self.assertLessEqual(c_stats["empirical_coverage"], 1.0)

        b5 = compute_b5_disagreement(te_view_probs)
        self.assertTrue(np.all((b5.pairwise_disagreement >= 0.0) & (b5.pairwise_disagreement <= 1.0)))
        self.assertTrue(np.all(b5.mean_pairwise_jsd >= -1e-9))

        is_conf = np.zeros(60, dtype=bool)
        is_conf[:20] = True
        m = compute_full_run_metrics(te_y, te_probs, b5.pairwise_disagreement, is_conflict=is_conf, pred_sets=c_res.pred_sets)
        self.assertIn("aurc", m)
        self.assertIn("r_80", m)
        self.assertIn("auroc", m)
        self.assertIn("fpr95", m)
        sel_tied = compute_selective_risk_and_aurc(te_y, te_probs, c_res.set_sizes)
        self.assertGreaterEqual(sel_tied["r_80"], 0.0)
        cd = compute_conflict_detection(is_conf, b5.mean_pairwise_jsd)
        self.assertTrue(0.0 <= cd["auroc"] <= 1.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed locally; runs on Kaggle/Colab T4")
    def test_torch_p4_and_baselines_b1_through_b3(self) -> None:
        from src.models.baselines.late_fusion import B1LateFusion, B2ConcatMLP, B2MCDropout, B3DeepEnsemble
        from src.models.baselines.mlp_backbone import MLPConfig

        (tr_v, tr_y), (vt_v, vt_y), (vc_v, vc_y), (te_v, te_y) = _make_synthetic_multiview()
        p4 = select_p4_natural_disagreement(tr_v, tr_y, vt_v, vt_y, te_v, n_classes=3, aux_seed=100, max_epochs=5)
        self.assertEqual(p4.aux_seed, 100)
        self.assertEqual(p4.aux_view_preds.shape, (3, 60))

        fast_cfg = MLPConfig(hidden_layers=1, hidden_width=32, dropout=0.2, max_epochs=8, batch_size=32, patience=4)
        b1 = B1LateFusion(n_classes=3, cfg=fast_cfg, seed=0).fit(tr_v, tr_y, vt_v, vt_y)
        out_b1 = b1.predict(te_v, per_view_temp=False)
        out_pv = b1.predict(te_v, per_view_temp=True)
        self.assertEqual(out_b1.probs.shape, (60, 3))
        self.assertEqual(out_pv.probs.shape, (60, 3))

        b2c = B2ConcatMLP(n_classes=3, cfg=fast_cfg, seed=0).fit(tr_v, tr_y, vt_v, vt_y)
        self.assertEqual(b2c.predict(te_v).probs.shape, (60, 3))

        b2m = B2MCDropout(n_classes=3, cfg=fast_cfg, n_passes=6, seed=0).fit(tr_v, tr_y, vt_v, vt_y)
        self.assertIsNotNone(b2m.predict(te_v).mutual_information)

        b3 = B3DeepEnsemble(n_classes=3, cfg=fast_cfg, n_members=3, seed=0).fit(tr_v, tr_y, vt_v, vt_y)
        self.assertEqual(b3.predict(te_v).probs.shape, (60, 3))

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed locally; runs on Kaggle/Colab T4")
    def test_torch_inline_ds9_ood_artifact_saving(self) -> None:
        from phases.phase_3_batch1_core_ds1_ds4.run_dataset import _save_ds9_ood_artifact
        from src.data.loaders import load_luma_ood_views
        from src.models.baselines.late_fusion import B1LateFusion
        from src.models.baselines.mlp_backbone import MLPConfig

        (tr_v, tr_y), (vt_v, vt_y), _, (te_v, te_y) = _make_synthetic_multiview()
        ood_raw = [v[:25].copy() for v in te_v]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            np.savez_compressed(
                str(tmp_dir / "luma_ood_frozen.npz"),
                y=np.zeros(25, dtype=np.int64),
                view_0=ood_raw[0],
                view_1=ood_raw[1],
                view_2=ood_raw[2],
            )
            loaded_ood, _ = load_luma_ood_views(tmp_dir)
            tr_s, eval_s, _ = fit_transform_splits(tr_v, {"val_tune": vt_v, "test": te_v, "ood": loaded_ood}, mode="StandardScaler")
            fast_cfg = MLPConfig(hidden_layers=1, hidden_width=16, dropout=0.1, max_epochs=4, batch_size=32, patience=2)
            b1 = B1LateFusion(n_classes=3, cfg=fast_cfg, seed=0).fit(tr_s, tr_y, eval_s["val_tune"], vt_y)
            o_id = b1.predict(eval_s["test"], per_view_temp=False)
            o_ood = b1.predict(eval_s["ood"], per_view_temp=False)
            is_ood = np.concatenate([np.zeros(len(te_y), dtype=bool), np.ones(25, dtype=bool)])
            y_dummy = np.concatenate([te_y, np.zeros(25, dtype=np.int64)])
            _save_ds9_ood_artifact(
                raw_logs_dir=tmp_dir / "raw_logs",
                method="B1",
                arm="equal_budget",
                split_seed=42,
                train_seed=0,
                y_id=te_y,
                y_dummy=y_dummy,
                is_ood=is_ood,
                probs_id=o_id.probs,
                probs_ood=o_ood.probs,
                unc_id=o_id.uncertainty,
                unc_ood=o_ood.uncertainty,
                coverage_target=0.80,
                git_commit="test",
                runtime_sec=0.1,
            )
            jp = tmp_dir / "raw_logs" / "DS9" / "B1" / "equal_budget" / "split_42_seed_0" / "ds9_ood.json"
            summary = validate_run_artifacts(jp, jp.with_suffix(".npz"))
            self.assertIn("ood_auroc", summary["metrics"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed locally; runs on Kaggle/Colab T4")
    def test_torch_all_5_evidential_models(self) -> None:
        from src.models.evidential.common import EvidentialConfig
        from src.models.evidential.models import EvidentialTrainer, get_authors_default_config

        (tr_v, tr_y), (vt_v, vt_y), _, (te_v, _) = _make_synthetic_multiview()
        for method in ["TMC", "ETMC", "RCML", "DBF", "TMUR"]:
            cfg = EvidentialConfig(
                arm="equal_budget",
                hidden_layers=1,
                hidden_width=32,
                dropout=0.1,
                max_epochs=4,
                batch_size=32,
                patience=2,
                lambda_weight=0.1,
            )
            trainer = EvidentialTrainer(method, num_classes=3, cfg=cfg, seed=0).fit(tr_v, tr_y, vt_v, vt_y)
            pred = trainer.predict(te_v)
            self.assertEqual(pred.probs.shape, (60, 3))
            self.assertEqual(len(pred.view_beliefs), 3)
            self.assertTrue(np.all((pred.uncertainty >= 0.0) & (pred.uncertainty <= 1.0 + 1e-5)))

            def_cfg = get_authors_default_config(method, "DS6")
            self.assertEqual(def_cfg.arm, "authors_defaults")

    def test_runner_cli_help_and_notebook05_json(self) -> None:
        for script in [
            EXP_ROOT / "phases" / "phase_3_batch1_core_ds1_ds4" / "run_dataset.py",
            EXP_ROOT / "phases" / "phase_4_batch2_full_ds5_ds9" / "run_luma_ood.py",
        ]:
            res = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
        nb05 = json.loads((EXP_ROOT / "notebooks" / "05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb").read_text(encoding="utf-8"))
        self.assertIn("cells", nb05)

    def test_diagnostics_probes_and_io_schema(self) -> None:
        rng = np.random.default_rng(9)
        y = np.arange(40) % 4
        s_clean = [rng.uniform(5.0, 10.0, size=(40,)) for _ in range(4)]
        s_conf = [rng.uniform(10.0, 20.0, size=(40,)) for _ in range(4)]
        p1 = compute_probe1_evidence_scale(s_clean, s_conf)
        self.assertTrue(p1["exploratory"])
        self.assertGreater(p1["mean_rho_scale"], 1.0)

        beliefs = [rng.dirichlet(np.ones(4), size=40) * 0.8 for _ in range(4)]
        p2 = compute_probe2_dempster_spread(beliefs)
        self.assertIn("p95", p2["C_max_spread"])
        self.assertIn("r_sing_1e-4", p2)

        alphas = [rng.uniform(1.0, 5.0, size=(40, 4)) for _ in range(4)]
        probs = [rng.dirichlet(np.ones(4), size=40) for _ in range(4)]
        p3 = compute_probe3_fusion_isolation(alphas, probs, y, view_counts=(2, 3, 4))
        self.assertTrue(p3["exploratory"])
        self.assertEqual(len(p3["records"]), 3 * 6)

        sub = subsample_train_indices(np.arange(40), y, fraction=0.50, seed=42)
        self.assertEqual(len(sub), 20)

    def test_stats_and_phase5_cli_pipeline(self) -> None:
        with self.assertRaises(ValueError):
            run_demsar_comparison(["DS1", "DS2", "DS3", "DS4"], ["M1", "M2", "M3"], np.ones((4, 3)), [("M1", "M2")])
        with self.assertRaises(ValueError):
            too_many = [("M1", "M2")] * 7
            run_demsar_comparison([f"DS{i}" for i in range(1, 9)], ["M1", "M2", "M3"], np.ones((8, 3)), too_many)

        adj, rej = holm_bonferroni([0.005, 0.02, 0.40], alpha=0.05)
        self.assertEqual(rej, [True, True, False])
        self.assertAlmostEqual(adj[0], 0.015)

        boot = paired_bootstrap_ci(np.ones(20), np.zeros(20), n_boot=200, seed=42)
        self.assertAlmostEqual(boot["mean_diff"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw_logs"
            tables_dir = tmp_dir / "tables"
            rng = np.random.default_rng(123)

            methods = ["TMC", "RCML", "B1", "B5"]
            for ds_id in [f"DS{i}" for i in range(1, 10)]:
                for m in methods:
                    for proto in ["clean", "P1_fixed_prototype", "P2_random_other_class"]:
                        y_true = np.arange(30) % 3
                        probs = rng.dirichlet(np.ones(3), size=30).astype(np.float32)
                        unc = rng.uniform(0.0, 1.0, size=30).astype(np.float32)
                        is_conf = np.zeros(30, dtype=bool)
                        if proto != "clean":
                            is_conf[:10] = True
                        metrics = {
                            "accuracy": 0.7,
                            "ece": 0.05,
                            "nll": 0.6 if m != "B1" else 0.4,
                            "brier": 0.3,
                            "aurc": 0.2,
                            "r_80": 0.15,
                            "auroc": 0.85 if (proto == "P1_fixed_prototype" and m == "TMC") else 0.65,
                            "fpr95": 0.25,
                        }
                        jp, npzp = save_run_artifacts(
                            raw_logs_dir=raw_dir,
                            dataset=ds_id,
                            method=m,
                            arm="equal_budget",
                            split_seed=42,
                            train_seed=0,
                            protocol=proto,
                            y_true=y_true,
                            probs=probs,
                            uncertainty=unc,
                            is_conflict=is_conf,
                            metrics=metrics,
                            rate=0.30 if proto != "clean" else 0.0,
                            exploratory={"probe_1": {"rho_scale": 1.2}} if m == "TMC" else {},
                        )
                        validate_run_artifacts(jp, npzp)

            # Non-run metadata JSONs (Optuna tuning cache + Probe 3 summary) must be skipped by --strict
            (raw_dir / "DS6" / "tuning").mkdir(parents=True, exist_ok=True)
            (raw_dir / "DS6" / "tuning" / "TMC_best_params.json").write_text('{"best_params": {}}', encoding="utf-8")
            (raw_dir / "DS1").mkdir(parents=True, exist_ok=True)
            (raw_dir / "DS1" / "probe3_split_42_seed_0.json").write_text('{"exploratory": true}', encoding="utf-8")

            phase5_dir = EXP_ROOT / "phases" / "phase_5_statistical_synthesis"
            res_agg = subprocess.run(
                [sys.executable, str(phase5_dir / "aggregate_logs.py"), "--mode", "local", "--raw-dir", str(raw_dir), "--out-dir", str(tables_dir), "--strict"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_agg.returncode, 0, res_agg.stdout + res_agg.stderr)

            res_refuse = subprocess.run(
                [sys.executable, str(phase5_dir / "run_demsar_and_bootstrap.py"), "--mode", "local", "--aggregated-csv", str(tables_dir / "aggregated_runs.csv"), "--out-json", str(tables_dir / "stats.json")],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_refuse.returncode, 0)

            res_stats = subprocess.run(
                [sys.executable, str(phase5_dir / "run_demsar_and_bootstrap.py"), "--mode", "local", "--aggregated-csv", str(tables_dir / "aggregated_runs.csv"), "--out-json", str(tables_dir / "stats.json"), "--allow-unfrozen-dry-run"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_stats.returncode, 0, res_stats.stdout + res_stats.stderr)
            stats_out = json.loads((tables_dir / "stats.json").read_text(encoding="utf-8"))
            self.assertFalse(stats_out["external_validity_ds9"]["pooled_in_wilcoxon"])
            self.assertIn("P1_vs_P2_mean_auroc", stats_out["rq3_protocol_sensitivity"])

            res_exp = subprocess.run(
                [sys.executable, str(phase5_dir / "generate_exploratory_probes.py"), "--mode", "local", "--raw-dir", str(raw_dir), "--out-json", str(tables_dir / "exploratory.json")],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_exp.returncode, 0, res_exp.stdout + res_exp.stderr)
            exp_out = json.loads((tables_dir / "exploratory.json").read_text(encoding="utf-8"))
            self.assertTrue(exp_out["exploratory"])
            self.assertFalse(exp_out["pooled_in_confirmatory"])


if __name__ == "__main__":
    unittest.main()
