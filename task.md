# Team 2 Experimentation & Audit Task Tracker (`task.md`)

> **Project:** Does Evidential Fusion Know When Views Disagree? An Equal-Budget Audit of Trusted Multi-View Classifiers Under Controlled View Conflict  
> **Target Journal:** *Information Fusion* (Elsevier; 10–35 pages, strict $\le 50$ references)  
> **Team 2 Members:** Shuvodwip Saha (`Shuvodwip`), Monowar Hossain Shuvo (`Shuvo`), `Tamim` | **Mentor:** Md. Hamid Hosen | **Lab Lead:** Kishor Morol  
> **Pipeline & Setup Authority:**  
> - Playbook: [`team2_execution_setup.md`](../team_work/team2_execution_setup.md)  
> - Architecture & Roadmap: [`recommended_final_pipeline_the_diagnostic_audit_architecture.md`](../candidate_pipelines/recommended_final_pipeline_the_diagnostic_audit_architecture.md)  
> - Datasets: [`Selected_Datasets_Shortlist.md`](../dataset_selection/Selected_Datasets_Shortlist.md) | Models: [`Model_and_Training_Architecture_Plan.md`](../model_selection/Model_and_Training_Architecture_Plan.md)

---

## Status Legend & Progress Overview

* `[ ]` Pending | `[/]` In Progress | `[x]` Done (verified) | `[!]` Blocked / Needs Mentor Review
* **Current Milestone:** **Phase 0 (`P0.1`–`P0.4` — Scripts Implemented & Tested; Awaiting Raw Datasets, LUMA GPU Run & Mentor Freeze)**

| Phase | Folder | Primary Notebook(s) | Owner(s) | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Phase 0: Data & Freeze** | [`phases/phase_0_data_and_freeze/`](./phases/phase_0_data_and_freeze/README.md) | [`00_step0_data_verify_and_luma.ipynb`](./notebooks/00_step0_data_verify_and_luma.ipynb) | All + Mentor | `[/]` |
| **Phase 1: Author Reproduction** | [`phases/phase_1_reproduce_tmc_rcml/`](./phases/phase_1_reproduce_tmc_rcml/README.md) | [`01_step1_reproduce_tmc_rcml_ds1.ipynb`](./notebooks/01_step1_reproduce_tmc_rcml_ds1.ipynb) | Tamim + All | `[ ]` |
| **Phase 2: Code & `DS1` Pilot** | [`phases/phase_2_pilot_ds1/`](./phases/phase_2_pilot_ds1/README.md) | [`02_step2_pilot_ds1_12methods.ipynb`](./notebooks/02_step2_pilot_ds1_12methods.ipynb) | Tamim + All | `[/]` |
| **Phase 3: Batch 1 (`DS1–DS4`)** | [`phases/phase_3_batch1_core_ds1_ds4/`](./phases/phase_3_batch1_core_ds1_ds4/README.md) | [`03_step3_4_run_tamim_ds1_ds4_ds8.ipynb`](./notebooks/03_step3_4_run_tamim_ds1_ds4_ds8.ipynb), [`04_step3_4_run_shuvodwip_ds2_ds3_ds5.ipynb`](./notebooks/04_step3_4_run_shuvodwip_ds2_ds3_ds5.ipynb) | Tamim, Shuvodwip | `[ ]` |
| **Phase 4: Batch 2 (`DS5–DS9` + `Probe 4`)** | [`phases/phase_4_batch2_full_ds5_ds9/`](./phases/phase_4_batch2_full_ds5_ds9/README.md) | Notebooks `03`, `04`, [`05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb`](./notebooks/05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb) | Tamim, Shuvodwip, Shuvo | `[ ]` |
| **Phase 5: Statistical Synthesis** | [`phases/phase_5_statistical_synthesis/`](./phases/phase_5_statistical_synthesis/README.md) | [`06_step5_6_aggregate_stats_and_plots.ipynb`](./notebooks/06_step5_6_aggregate_stats_and_plots.ipynb) | Shuvo + All | `[/]` |
| **Phase 6: Paper & Submission** | [`phases/phase_6_paper_artifacts/`](./phases/phase_6_paper_artifacts/README.md) | [`06_step5_6_aggregate_stats_and_plots.ipynb`](./notebooks/06_step5_6_aggregate_stats_and_plots.ipynb) | Authors + Mentor | `[ ]` |

---

## Phase 0 — Data Ingestion, Verification, Frozen LUMA & Pre-Registration Lock
**Folder:** [`phases/phase_0_data_and_freeze/`](./phases/phase_0_data_and_freeze/README.md) | **Notebook:** [`00_step0_data_verify_and_luma.ipynb`](./notebooks/00_step0_data_verify_and_luma.ipynb)

- [/] **P0.1 — Gather & Verify Tabular Multi-View `.mat` Files (`DS1–DS8`)** *(Owner: All)*
  - Fetch feature files in priority order: `RCML` (`jiajunsi/RCML`) $\rightarrow$ `TMC` (`Han-Zongbo/TMC`) $\rightarrow$ `YilinZhang107/Multi-view-Datasets` (and UCI #72 for `DS1`).
  - `phases/phase_0_data_and_freeze/verify_datasets.py` + `src/data/loaders.py` implemented & unit-tested (`tests/test_phase0.py`, `7/7` pass): verifies $(N, K, V, d_v)$ dimensions for `DS1–DS8`, rejects **`Scene15` `605d` `LandUse-21` swap** (requires `119d` `20/59/40`), and logs SHA-256 checksums. Verified on disk: **`DS6`** (`CUB.mat`, `600/10/2`, `sha256=2fa9f3f4d750...`) & **`DS7`** (`Animal.npz`, `AwA2` stratified `10,158/50/2` frozen `AlexNet+VGG19`, `sha256=4023893204e4...`).
  - **Pass Gate (Pending Data):** Gather/verify `DS1–DS5, DS8`; commit full SHA-256 manifest, upload shared Private Kaggle Dataset (`team2-mv-datasets`), and set `repository.url` in [`configs/environment.yaml`](./configs/environment.yaml).
- [/] **P0.2 — Extract Frozen `DS9 (LUMA)` Embeddings Once** *(Owner: Shuvo)*
  - `phases/phase_0_data_and_freeze/extract_luma_frozen.py` implemented, Kaggle T4 GPU extraction completed, and local verification passed (`verify_datasets.py --include-luma --strict`):
    - `luma_id_frozen.npz`: `25,200` ID samples, `42` classes, `dims=[512, 768, 768]`, `sha256=57fa76629e21...`
    - `luma_ood_frozen.npz`: `3,859` OOD samples, `8` classes, `dims=[512, 768, 768]`, `sha256=dd9e6e4cdc5d...`
  - **Pass Gate (Pending Kaggle Dataset Upload):** Upload `luma_id_frozen.npz`, `luma_ood_frozen.npz`, `luma_manifest.json` to Private Kaggle Dataset `team2-luma-frozen` (shared with team).
- [/] **P0.3 — Generate & Commit Deterministic `60 / 10 / 10 / 20` Split Indices** *(Owner: All)*
  - `phases/phase_0_data_and_freeze/generate_splits.py` + `src/data/splits.py` implemented & unit-tested across all `DS1–DS9` sizes for split seeds **`42, 123, 999`** (`60% train / 10% val_tune / 10% val_cal / 20% test`). Generated & verified on disk: **`DS6_splits.npz`** (`360/60/60/120`, `sha256=51c865bd0f79...`), **`DS7_splits.npz`** (`6094/1016/1016/2032`, `sha256=3548abc9859e...`), and **`DS9_splits.npz`** (`15120/2520/2520/5040`, `sha256=a0c253aea63c...`).
  - **Pass Gate (Pending Data):** Generate & commit remaining `{DS1..DS5, DS8}_splits.npz` + `splits_manifest.json` in [`splits/`](./splits).
- [ ] **P0.4 — Pre-Registration Design Freeze (Mentor Sign-Off)** *(Owner: Mentor + All)*
  - Populate all `TO_FREEZE_BY_MENTOR` fields in [`configs/preregistration.yaml`](./configs/preregistration.yaml): $\le 6$ named Holm-Wilcoxon comparison pairs per RQ (`RQ1–RQ4`), $\delta$ (`H1`), NI margin (`H2`), Kendall $\tau$ threshold (`H3`), coverage (`80%` for $R_{80}$), exact `B5` score (`pairwise disagreement + JSD`), `P1` rates (`10/30/50%`), `P3` $\sigma$ grid, `15`-bin ECE, and `P4` aux selector `seed = 100`.
  - **Pass Gate:** Frozen parameters dated and signed off in [`HANDOFF.md`](../information-fusion/HANDOFF.md) and [`main.tex`](../information-fusion/team2/paper/main.tex) **before any test run**.

---

## Phase 1 — Unchanged Author Code Reproduction & `TMC` Conflict Audit (`DS1`)
**Folder:** [`phases/phase_1_reproduce_tmc_rcml/`](./phases/phase_1_reproduce_tmc_rcml/README.md) | **Notebook:** [`01_step1_reproduce_tmc_rcml_ds1.ipynb`](./notebooks/01_step1_reproduce_tmc_rcml_ds1.ipynb)

- [ ] **P1.1 — Inspect Official Conflict/Noise Implementations (`TMC` & `RCML`)** *(Owner: Tamim + All)*
  - Clone [`Han-Zongbo/TMC`](https://github.com/Han-Zongbo/TMC) and [`jiajunsi/RCML`](https://github.com/jiajunsi/RCML); inspect how `TMC` injects noise/conflict (`Gaussian noise` / corruption) vs. `RCML`'s `data.py` `addConflict()` (first sample of `y+1`).
  - **Pass Gate:** Exact line-level notes documented before making any general claims about TMVC conflict protocols.
- [ ] **P1.2 — Reproduce `TMC` and `RCML` Unchanged on `DS1 (Handwritten)`** *(Owner: Tamim)*
  - Run `phases/phase_1_reproduce_tmc_rcml/run_tmc_rcml_unchanged_ds1.py` using each repo's **authors' code, defaults, splits, and repo normalization** (shared data loader only). If paper and code differ, follow the code and log the difference.
  - **Pass Gate:** Reproduced clean & conflict accuracy/uncertainty metrics vs. reported paper numbers logged in [`HANDOFF.md`](../information-fusion/HANDOFF.md).

---

## Phase 2 — Shared Core `src/` Implementation & `DS1` Full 12-Method Pilot
**Folder:** [`phases/phase_2_pilot_ds1/`](./phases/phase_2_pilot_ds1/README.md) | **Notebook:** [`02_step2_pilot_ds1_12methods.ipynb`](./notebooks/02_step2_pilot_ds1_12methods.ipynb)

- [/] **P2.1 — Implement Data Loaders, Train-Only Scalers & Unbiased `P4` Selector (`src/data/`, `src/protocols/`)** *(Owner: All)*
  - Implemented `src/data/scalers.py` (`StandardScaler` + `MinMax` train-only), `src/protocols/conflict.py` (`P1–P4` + `aux_seed=100` guard), and `src/protocols/liu_2d.py` (`<m(empty), difBetP>`). Zero-leakage, `P1–P3`, and `Liu 2D` tests pass locally; `P4` PyTorch training test skipped locally (`torch` runs on Kaggle/Colab).
- [/] **P2.2 — Implement `5` Evidential Models & `7` Baseline Configs (`src/models/`)** *(Owner: Tamim, Shuvodwip, Shuvo)*
  - Implemented all `5` evidential models (`TMC, ETMC, RCML, DBF, TMUR` grounded in `_ref_repos/`) in `src/models/evidential/{common.py,models.py}` and all `7` baselines in `src/models/baselines/{mlp_backbone.py,late_fusion.py,posthoc.py}`; `py_compile` passes locally, Kaggle T4 execution of `test_torch_*` pending.
- [x] **P2.3 — Implement Probes 1–4, Metrics & `JSON + .npz` Output Schema (`src/diagnostics/`, `src/evaluation/`)** *(Owner: Shuvo + All)*
  - Implemented `src/diagnostics/probes.py` (`Probes 1–4`, `exploratory: True`), `src/evaluation/metrics.py`, and `src/evaluation/io_schema.py` (`save_run_artifacts`, `validate_run_artifacts`), all verified via `tests/test_phase2_and_phase5.py`.
- [ ] **P2.4 — Execute Full `DS1 (Handwritten)` Pilot & Timing Gate** *(Owner: Tamim)*
  - Run `02_step2_pilot_ds1_12methods.ipynb`: all `12` methods (`5` evidential [default + 50 Optuna] + `7` baselines) $\times$ `9` runs (`3 split × 3 train seeds`) $\times$ `Clean + P1–P4` + `Liu 2D` + `Probes 1–3`.
  - **Pass Gate:** Pilot finishes cleanly; wall-clock T4 GPU timing confirms total budget (`~45–60` GPU-hrs across 3 members); **pin exact package versions in `requirements.txt`** and freeze repo commit hash.

---

## Phase 3 — Batch 1 Core Multi-View Execution (`DS1–DS4` + `Probe 3`)
**Folder:** [`phases/phase_3_batch1_core_ds1_ds4/`](./phases/phase_3_batch1_core_ds1_ds4/README.md) | **Notebooks:** [`03_step3_4_run_tamim_ds1_ds4_ds8.ipynb`](./notebooks/03_step3_4_run_tamim_ds1_ds4_ds8.ipynb), [`04_step3_4_run_shuvodwip_ds2_ds3_ds5.ipynb`](./notebooks/04_step3_4_run_shuvodwip_ds2_ds3_ds5.ipynb)

- [ ] **P3.1 — Run `DS1` (Handwritten) & `DS4` (LandUse-21) + `Probe 3 (DS1)` on T4 GPU** *(Owner: Tamim)*
- [ ] **P3.2 — Run `DS2` (Scene15) & `DS3` (Caltech-20) + `Probe 3 (DS3)` on T4 GPU** *(Owner: Shuvodwip)*
- [ ] **P3.3 — Batch 1 Integrity Check** *(Owner: All)*
  - **Pass Gate:** All `DS1–DS4` `JSON + .npz` outputs saved and verified (`0` missing `method × protocol × split × seed` cells).

---

## Phase 4 — Batch 2 Full Suite Execution (`DS5–DS9` + `Probe 4`)
**Folder:** [`phases/phase_4_batch2_full_ds5_ds9/`](./phases/phase_4_batch2_full_ds5_ds9/README.md) | **Notebooks:** Notebooks `03`, `04`, [`05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb`](./notebooks/05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb)

- [ ] **P4.1 — Run `DS5` (HMDB51) + `Probe 4` (`25%/50%/100%` on `DS1, DS5`) on T4 GPU** *(Owner: Shuvodwip)*
- [/] **P4.2 — Run `DS6` (CUB-10), `DS7` (Animal), & `DS9` (`LUMA` ID + `3,859` OOD) on T4 GPU** *(Owner: Shuvo)*
  - **`DS6` (`CUB-10`) COMPLETE & VERIFIED:** Full `50`-trial Optuna + `9`-run execution finished on Kaggle T4 (`22.63 min`, `3,510` `.npz` + `3,510` run `.json` + `8` tuning `.json`, commit `712e9e4`, `0` missing cells).
  - **`DS7` (`Animal`) COMPLETE & VERIFIED:** Full `50`-trial Optuna (`~4.8 hr`) + `9`-run (`3.05 hr`) execution finished on Kaggle T4 (`~8 hr`, `3,510` `.npz` + `3,510` run `.json` + `8` tuning `.json`, commit `31005d6`, `0` missing cells).
  - **Pending:** `DS9` (`LUMA` ID + `3,859` OOD) Kaggle T4 test (`test_phase2_and_phase5.py` + `SMOKE_TEST = True`) and full run (GPU-resident batching + inline `DS9_OOD` reuse applied).
  - *(Note: Once `DS5` & `DS6` finish, the `>= 6`-dataset statistical fallback $p_{\min}=0.03125 < 0.05$ is secured; note `DS6` `val_cal = 60` sample variance.)*
- [ ] **P4.3 — Run `DS8` (NUS-WIDE-OBJECT) on T4 GPU** *(Owner: Tamim)*
- [ ] **P4.4 — Full `9`-Dataset Run-Log Completeness Check** *(Owner: All)*
  - **Pass Gate:** All `DS1–DS9` `JSON + .npz` files and `Probes 1–4` logs collected from the exact same committed repository hash.

---

## Phase 5 — Centralized Statistical & Diagnostic Synthesis
**Folder:** [`phases/phase_5_statistical_synthesis/`](./phases/phase_5_statistical_synthesis/README.md) | **Notebook:** [`06_step5_6_aggregate_stats_and_plots.ipynb`](./notebooks/06_step5_6_aggregate_stats_and_plots.ipynb)

- [/] **P5.1 — Merge All 3 Members' Logs & Verify Zero Missing Cells** *(Owner: Shuvo + All)*
  - Implemented `phases/phase_5_statistical_synthesis/aggregate_logs.py` (schema validation + completeness report + CSV export); verified on synthetic `DS1–DS9` logs. Pending real team run logs.
- [/] **P5.2 — Run Pre-Registered Confirmatory Inference (`RQ1–RQ4`)** *(Owner: Shuvo + All)*
  - Implemented `src/evaluation/stats.py` and `phases/phase_5_statistical_synthesis/run_demsar_and_bootstrap.py` (Friedman + Holm-Wilcoxon capped at `<= 6` pairs/`>= 6` datasets, 1,000-fold paired bootstrap 95% CIs, Kendall $\tau$/Spearman $\rho_s$, `R_80`, separate `DS9 LUMA` summary, freeze guard); verified on synthetic dry-run. Pending `P0.4` freeze + real run logs.
- [/] **P5.3 — Generate Exploratory Diagnostic Figures & Tables (`Liu 2D`, `Probes 1–4`)** *(Owner: Shuvodwip + All)*
  - Implemented `phases/phase_5_statistical_synthesis/generate_exploratory_probes.py` (explicitly tagging `exploratory=True`, `pooled_in_confirmatory=False`); verified on synthetic logs. Plotting + real run logs pending.

---

## Phase 6 — Paper Artifacts, Reproducibility Audit & *Information Fusion* Submission
**Folder:** [`phases/phase_6_paper_artifacts/`](./phases/phase_6_paper_artifacts/README.md) | **Notebook:** [`06_step5_6_aggregate_stats_and_plots.ipynb`](./notebooks/06_step5_6_aggregate_stats_and_plots.ipynb)

- [ ] **P6.1 — Export LaTeX Tables & Vector PDF/SVG Figures** *(Owner: Shuvo + All)*
  - Export scripts populate [`results/tables/`](./results/tables) and [`results/figures/`](./results/figures) and copy into [`information-fusion/team2/paper/`](../information-fusion/team2/paper).
- [ ] **P6.2 — Fresh-Clone Reproducibility & Public Release Check** *(Owner: All)*
  - Verify a fresh clone reproduces at least one summary table from committed outputs; package conflict suite & per-run logs with dataset licenses.
- [ ] **P6.3 — Author-Written Manuscript & Compliance Audit** *(Owner: Shuvo, Shuvodwip, Tamim + Mentor)*
  - Authors write all prose in [`main.tex`](../information-fusion/team2/paper/main.tex) (no `\todo{}` left; every number cites a committed script/output).
  - Verify `10–35` pages, strict **$\le 50$ references** with DOIs, internal non-Team-2 review logged in [`HANDOFF.md`](../information-fusion/HANDOFF.md), and **Generative AI declaration** placed before References.
