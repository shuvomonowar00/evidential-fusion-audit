"""Unit & CLI integration tests for Phase 0 data loading, validation, and splits."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.data.loaders import load_multiview_dataset, validate_dataset  # noqa: E402
from src.data.splits import load_dataset_splits, make_stratified_split, save_dataset_splits  # noqa: E402
from src.utils.env import load_all_configs  # noqa: E402


class TestPhase0Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.configs = load_all_configs(EXP_ROOT)
        cls.datasets_cfg = cls.configs["datasets"]

    def _write_synthetic_mat(self, path: Path, n: int, k: int, dims: list[int], transpose_views: bool = False) -> None:
        rng = np.random.default_rng(7)
        cell = np.empty((1, len(dims)), dtype=object)
        for idx, d in enumerate(dims):
            arr = rng.normal(size=(n, d)).astype(np.float32)
            cell[0, idx] = arr.T if transpose_views else arr
        # 1-indexed labels to verify 1..K -> 0..K-1 normalization
        y = ((np.arange(n) % k) + 1).reshape(-1, 1)
        savemat(str(path), {"X": cell, "Y": y})

    def test_load_and_validate_ds1_mat_transposed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ds1_cfg = self.datasets_cfg["main_datasets"]["DS1"]
            self._write_synthetic_mat(
                tmp_dir / "Handwritten.mat",
                n=ds1_cfg["samples"],
                k=ds1_cfg["classes"],
                dims=ds1_cfg["view_dims"],
                transpose_views=True,
            )
            ds = load_multiview_dataset("DS1", tmp_dir, self.datasets_cfg)
            report = validate_dataset(ds, ds1_cfg)
            self.assertTrue(report["passed"], report["errors"])
            self.assertEqual(ds.view_dims, ds1_cfg["view_dims"])
            self.assertEqual(int(ds.y.min()), 0)
            self.assertEqual(int(ds.y.max()), 9)

    def test_load_presplit_cub_mat_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rng = np.random.default_rng(19)
            savemat(
                str(tmp_dir / "CUB.mat"),
                {
                    "x1_train": rng.normal(size=(480, 1024)),
                    "x1_test": rng.normal(size=(120, 1024)),
                    "x2_train": rng.normal(size=(480, 300)),
                    "x2_test": rng.normal(size=(120, 300)),
                    "gt_train": ((np.arange(480) % 10) + 1).reshape(-1, 1),
                    "gt_test": ((np.arange(120) % 10) + 1).reshape(-1, 1),
                },
            )
            ds = load_multiview_dataset("DS6", tmp_dir, self.datasets_cfg)
            report = validate_dataset(ds, self.datasets_cfg["main_datasets"]["DS6"])
            self.assertTrue(report["passed"], report["errors"])
            self.assertEqual(ds.n_samples, 600)
            self.assertEqual(ds.view_dims, [1024, 300])

    def test_load_uci_mfeat_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mfeat_dir = tmp_dir / "mfeat"
            mfeat_dir.mkdir()
            rng = np.random.default_rng(11)
            for fname, dim in [("mfeat-fou", 76), ("mfeat-fac", 216), ("mfeat-kar", 64), ("mfeat-pix", 240), ("mfeat-zer", 47), ("mfeat-mor", 6)]:
                np.savetxt(str(mfeat_dir / fname), rng.normal(size=(2000, dim)), fmt="%.4f")
            ds = load_multiview_dataset("DS1", tmp_dir, self.datasets_cfg)
            report = validate_dataset(ds, self.datasets_cfg["main_datasets"]["DS1"])
            self.assertTrue(report["passed"], report["errors"])

    def test_scene15_landuse_swap_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ds2_cfg = self.datasets_cfg["main_datasets"]["DS2"]
            # Deliberately write 605d [40, 512, 53] LandUse dims under Scene15.mat
            self._write_synthetic_mat(tmp_dir / "Scene15.mat", n=4485, k=15, dims=[40, 512, 53])
            ds = load_multiview_dataset("DS2", tmp_dir, self.datasets_cfg)
            report = validate_dataset(ds, ds2_cfg)
            self.assertFalse(report["passed"])
            self.assertTrue(any("605d LandUse-21 swap" in err for err in report["errors"]))

    def test_stratified_splits_all_ds_sizes(self) -> None:
        seeds = self.datasets_cfg["splits"]["split_seeds"]
        all_specs = list(self.datasets_cfg["main_datasets"].items()) + [
            ("DS9", self.datasets_cfg["external_validity"]["DS9"])
        ]
        with tempfile.TemporaryDirectory() as tmp:
            splits_dir = Path(tmp)
            for ds_id, meta in all_specs:
                n = meta.get("samples") or meta.get("id_samples")
                k = meta.get("classes") or meta.get("id_classes")
                y = (np.arange(n, dtype=np.int64) % k)
                splits = [make_stratified_split(y, seed=s) for s in seeds]
                save_dataset_splits(splits_dir / f"{ds_id}_splits.npz", y, splits)

                for s in seeds:
                    loaded = load_dataset_splits(splits_dir, ds_id, seed=s, expected_y=y)
                    info = loaded.validate(y)
                    self.assertEqual(sum(info["sizes"].values()), n)
                    self.assertGreaterEqual(min(info["min_class_count"].values()), 1)

    def test_phase0_cli_scripts_and_notebook_json(self) -> None:
        phase0_dir = EXP_ROOT / "phases" / "phase_0_data_and_freeze"
        # Check --help works on all 3 scripts
        for script in ["verify_datasets.py", "extract_luma_frozen.py", "generate_splits.py"]:
            res = subprocess.run([sys.executable, str(phase0_dir / script), "--help"], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)

        # End-to-end verify_datasets.py + generate_splits.py on synthetic DS1 & DS2
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            splits_dir = tmp_path / "splits"
            out_json = tmp_path / "verify.json"
            data_dir.mkdir()

            ds1_cfg = self.datasets_cfg["main_datasets"]["DS1"]
            ds2_cfg = self.datasets_cfg["main_datasets"]["DS2"]
            self._write_synthetic_mat(data_dir / "Handwritten.mat", ds1_cfg["samples"], ds1_cfg["classes"], ds1_cfg["view_dims"])
            self._write_synthetic_mat(data_dir / "Scene15.mat", ds2_cfg["samples"], ds2_cfg["classes"], ds2_cfg["view_dims"])

            v_res = subprocess.run(
                [
                    sys.executable,
                    str(phase0_dir / "verify_datasets.py"),
                    "--mode",
                    "local",
                    "--data-dir",
                    str(data_dir),
                    "--datasets",
                    "DS1",
                    "DS2",
                    "--out-json",
                    str(out_json),
                    "--strict",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(v_res.returncode, 0, v_res.stdout + v_res.stderr)
            manifest = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(manifest["summary"]["passed"], 2)

            s_res = subprocess.run(
                [
                    sys.executable,
                    str(phase0_dir / "generate_splits.py"),
                    "--mode",
                    "local",
                    "--data-dir",
                    str(data_dir),
                    "--out-dir",
                    str(splits_dir),
                    "--datasets",
                    "DS1",
                    "DS2",
                    "--strict",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(s_res.returncode, 0, s_res.stdout + s_res.stderr)
            self.assertTrue((splits_dir / "DS1_splits.npz").exists())
            self.assertTrue((splits_dir / "DS2_splits.npz").exists())

        # Validate notebook JSON structure
        nb_path = EXP_ROOT / "notebooks" / "00_step0_data_verify_and_luma.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertIn("cells", nb)

    def test_compiled_luma_loader(self) -> None:
        import pandas as pd
        from phases.phase_0_data_and_freeze.extract_luma_frozen import _load_compiled_luma_records

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            audio_dir = data_dir / "audio"
            audio_dir.mkdir(parents=True)
            for tag, labels in [("train", ["man", "boy"]), ("test", ["man"]), ("ood", ["whale"])]:
                pd.DataFrame({"image": [np.zeros((32, 32, 3), dtype=np.uint8) for _ in labels], "label": labels}).to_pickle(
                    data_dir / f"image_data_{tag}.pickle"
                )
                pd.DataFrame({"path": [f"{tag}_{i}.wav" for i in range(len(labels))]}).to_csv(
                    audio_dir / f"datalist_{tag}.csv", index=False
                )
                pd.DataFrame({"text": [f"sample {tag} {i}" for i in range(len(labels))]}).to_csv(
                    data_dir / f"text_data_{tag}.tsv", sep="\t", index=False
                )
            id_rec, ood_rec = _load_compiled_luma_records(root)
            self.assertEqual(len(id_rec["label"]), 3)
            self.assertEqual(ood_rec["label"], ["whale"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
