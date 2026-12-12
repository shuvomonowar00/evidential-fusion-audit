# Team 2 Experimentation Session Handoff (`experimentation/HANDOFF.md`)

> **Purpose:** Token-optimized coding & Kaggle/Colab execution handoff for Team 2 (`experimentation/`).  
> **Parent Master Handoff:** [`../HANDOFF.md`](../HANDOFF.md) (overall Team 2 research context, journal rules, & literature links).  
> **Formal Lab Ledger:** [`../information-fusion/HANDOFF.md`](../information-fusion/HANDOFF.md) (mentor sign-offs & Step 1 reproduction logs — do not overwrite). Keep `experimentation/HANDOFF.md` under ~120 lines and update it at the end of every coding session.

---

## 1. Grounded Project Context (Pointer Index — Do Not Duplicate)
* **Project & Journal:** *Information Fusion* (Elsevier; `10–35` pages, strict `<= 50` references, author-written prose, Generative AI declaration before References).
* **Team 2 Scope & Rules:** [`../GEMINI.md`](../GEMINI.md) (Team 2 only; **never read/modify/reference `team3/` or root `paper/main.tex`**).
* **Authoritative Specs (All Synchronized):**
  * Operational Rules: [`../team_work/team2_execution_setup.md`](../team_work/team2_execution_setup.md)
  * Architecture & Step 0–6 Roadmap: [`../candidate_pipelines/recommended_final_pipeline_the_diagnostic_audit_architecture.md`](../candidate_pipelines/recommended_final_pipeline_the_diagnostic_audit_architecture.md)
  * Datasets (`DS1–DS8` + `DS9 LUMA` + `DS10–DS11` backups): [`../dataset_selection/Selected_Datasets_Shortlist.md`](../dataset_selection/Selected_Datasets_Shortlist.md)
  * Models (`5` evidential + `4` trained + `3` post-hoc = `12` methods): [`../model_selection/Model_and_Training_Architecture_Plan.md`](../model_selection/Model_and_Training_Architecture_Plan.md)
  * Live Checklist (`P0.1 -> P6.3`): [`./task.md`](./task.md) | High-Level Tracker: [`../TASKS.md`](../TASKS.md)

---

## 2. Locked Experimental Protocol (Synchronized Ground Truth)
* **Active Owners (`3` Members):** **Tamim** (`DS1, DS4, DS8 + Probe 3 DS1` + Step 1/2 pilot), **Shuvodwip** (`DS2, DS3, DS5 + Probe 3 DS3 + Probe 4 DS1/DS5`), **Shuvo** (`DS6, DS7, DS9 LUMA` + Step 0 frozen LUMA extraction + Step 5/6 synthesis).
* **Splits & Seeds (`9` runs):** `60% train / 10% val_tune / 10% val_cal (untouched B4 conformal) / 20% test`; `split seeds [42, 123, 999]` $\times$ `train seeds [0, 1, 2]`.
* **Leakage & Scaling:** Equal-budget audit uses train-only `StandardScaler`; Step 1 & Authors' Defaults arm keep each repo's published normalization (also train-only). `B1` trains per-view CE losses standalone; `P4` uses separate auxiliary per-view CE MLPs (`seed = 100`, non-`B1`).
* **Stats & Diagnostics:** Friedman + Holm-Wilcoxon capped at **`<= 6` named pairs per RQ** (`DS1–DS8`, min fallback = **`6` datasets**, never `4`), 1,000-fold paired bootstrap CIs, Kendall $\tau$/Spearman $\rho_s$, `R_80`. `Liu 2D` and `Stage 4 Probes 1–4` (`Probe 2` spread quantiles of $C, K$; `Probe 3` `TMC` evidential / `B1` softmax heads) remain tagged **exploratory**.
* **Outputs:** Every Kaggle T4 GPU run writes both summary `JSON` and per-sample `.npz` score arrays immediately to `OUT_DIR`.

---

## 3. Verified Workspace State (Last Updated: `2026-12-12`)

### Done & Verified on Disk
* All 5 configs created and YAML-validated in [`./configs/`](./configs): `datasets.yaml`, `search_space.yaml`, `protocols.yaml`, `preregistration.yaml`, `environment.yaml`.
* Unified Kaggle/Colab/Local runtime helper updated & tested: [`./src/utils/env.py`](./src/utils/env.py) + `notebooks/00..06` now support cloning `experimentation/` directly as the GitHub repo root (as well as nested `repo/experimentation/`).
* Phase 0 core data & split modules implemented: [`./src/data/loaders.py`](./src/data/loaders.py) (`.mat`/pre-split `.mat`/HDF5/UCI/`npz` loaders + SHA-256 + `Scene15` `119d` vs `605d` guard) and [`./src/data/splits.py`](./src/data/splits.py) (`60/10/10/20` stratified split generator & disjointness/balance checks).
* Phase 0 scripts implemented in [`./phases/phase_0_data_and_freeze/`](./phases/phase_0_data_and_freeze): `verify_datasets.py`, `extract_luma_frozen.py`, `generate_splits.py`; [`./notebooks/00_step0_data_verify_and_luma.ipynb`](./notebooks/00_step0_data_verify_and_luma.ipynb) wired to execute them; unit & CLI tests passing in [`./tests/test_phase0.py`](./tests/test_phase0.py) (`python -m unittest experimentation/tests/test_phase0.py -v`: `7/7` passed).
* **Verified Real Datasets & Committed Splits (`DS6`, `DS7`, `DS9` — All 3 Shuvo Datasets Complete Locally):**
  * `DS6` (`CUB.mat`): `PASS` (`N=600, K=10, V=2, dims=[1024, 300], sha256=2fa9f3f4d750...`); `splits/DS6_splits.npz` (`360/60/60/120`, `sha256=51c865bd0f79...`).
  * `DS7` (`Animal.npz` from `AwA2`, team-agreed replacement for Baidu-blocked `AwA1`): `PASS` (`N=10,158, K=50, V=2, dims=[4096, 4096]`, frozen `AlexNet fc7 + VGG19 fc7`, `sha256=4023893204e4...`); `splits/DS7_splits.npz` (`6094/1016/1016/2032`, `sha256=3548abc9859e...`).
  * `DS9` (`LUMA` frozen via `resnet18`, `wav2vec2-base`, `bert-base-uncased`): `PASS` (`25,200` ID / `42` cls `sha256=57fa76629e21...` + `3,859` OOD / `8` cls `sha256=dd9e6e4cdc5d...`, `dims=[512, 768, 768]`); `splits/DS9_splits.npz` (`15120/2520/2520/5040`, `sha256=a0c253aea63c...`).
* All `12` methods (`5` evidential + `7` baselines), Phase 3/4 runners & Phase 5 synthesis implemented and verified (`test_phase0.py`: `7/7` local; `test_phase2_and_phase5.py`: **`8/8` PASS on Kaggle T4 GPU** prior to `2026-12-12` `DS9` edits):
  * **`DS6` (`CUB-10`) Full Run Complete & Verified (`22.63 min`, commit `712e9e4`):** `50`-trial Optuna + `9` runs $\rightarrow$ `3,510` `.npz` + `3,510` run `.json` + `8` tuning `.json` in `results/DS6_results/DS6/` (`0` missing cells).
  * **`DS7` (`Animal`) Full Run Complete & Verified (`~8 hr`, commit `31005d6`):** `50`-trial Optuna (`~4.8 hr`) + `9` runs (`3.05 hr`) $\rightarrow$ `3,510` `.npz` + `3,510` run `.json` + `8` tuning `.json` in `results/DS7_results/DS7/` (`0` missing cells).
  * **`DS9` Speedup & Phase 5 Filter Updates (Uncommitted locally, pending Kaggle T4 test):** Replaced CPU `DataLoader` with GPU-resident `torch.randperm` batching in `models.py`, `mlp_backbone.py`, & `conflict.py`; added inline `DS9_OOD` evaluation (`load_luma_ood_views`, `_save_ds9_ood_artifact`) inside `run_dataset.py` + fixed `B1` resume check in `run_luma_ood.py`; updated `aggregate_logs.py` & `generate_exploratory_probes.py` to skip `tuning/*_best_params.json` and `probe3_split_*.json`; added unit tests in `test_phase2_and_phase5.py`.
  * `P2.1`: [`./src/data/scalers.py`](./src/data/scalers.py), [`./src/protocols/conflict.py`](./src/protocols/conflict.py) (`P1–P4`), [`./src/protocols/liu_2d.py`](./src/protocols/liu_2d.py).
  * `P2.2` Models: [`./src/models/evidential/{common.py,models.py}`](./src/models/evidential/models.py) (`TMC, ETMC, RCML, DBF, TMUR`), [`./src/models/baselines/{mlp_backbone.py,late_fusion.py,posthoc.py}`](./src/models/baselines/late_fusion.py) (`B1, B1-PV, B2-Concat, B2-MCD, B3, B4, B5`).
  * `P2.3` Diagnostics & Eval (`Shuvo`): [`./src/evaluation/metrics.py`](./src/evaluation/metrics.py), [`./src/evaluation/io_schema.py`](./src/evaluation/io_schema.py), [`./src/diagnostics/probes.py`](./src/diagnostics/probes.py) (`Probes 1–4`, `exploratory: True`).
  * `Phase 3/4` Runners: [`./phases/phase_3_batch1_core_ds1_ds4/run_dataset.py`](./phases/phase_3_batch1_core_ds1_ds4/run_dataset.py) & [`./phases/phase_4_batch2_full_ds5_ds9/run_luma_ood.py`](./phases/phase_4_batch2_full_ds5_ds9/run_luma_ood.py), wired into [`./notebooks/05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb`](./notebooks/05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb).
  * `Phase 5` Synthesis (`Shuvo`): [`./src/evaluation/stats.py`](./src/evaluation/stats.py), [`./phases/phase_5_statistical_synthesis/`](./phases/phase_5_statistical_synthesis) (`aggregate_logs.py`, `run_demsar_and_bootstrap.py`, `generate_exploratory_probes.py`), wired into [`./notebooks/06_step5_6_aggregate_stats_and_plots.ipynb`](./notebooks/06_step5_6_aggregate_stats_and_plots.ipynb).

### Still Pending / Un-Frozen Placeholders (Zero Hallucination Check)
* **Remaining runs & raw data:** `DS9` (`LUMA` ID + OOD) Kaggle T4 verification (`test_phase2_and_phase5.py` + `SMOKE_TEST = True`) and full run (`Shuvo`); `DS1–DS5`, `DS8` `.mat` staging/splits/runs (`Tamim`, `Shuvodwip`); `phases/phase_1_reproduce_tmc_rcml/`, `run_probe4.py`, `phases/phase_6_paper_artifacts/`.
* `configs/preregistration.yaml`: `status: PENDING_MENTOR_FREEZE`; margins (`H1–H3`) and `preregistered_holm_pairs` remain `TO_FREEZE_BY_MENTOR` (team-owned).
* `requirements.txt`: versions unpinned until Step 2 (`DS1` / `DS6`) pilot pin.

---

## 4. Exact Current Milestone & Next Actions
* **Current Milestone:** **Phase 4 (`P4.2` — `DS6` & `DS7` Complete & Verified; `DS9` Optimized & Ready for Kaggle T4)** in [`./task.md`](./task.md).
* **Immediate Next Tasks:**
  1. Commit & push `experimentation/` updates to GitHub (`shuvomonowar00/evidential-fusion-audit`).
  2. On Kaggle T4: run `python -m unittest experimentation/tests/test_phase2_and_phase5.py -v` + `notebook 05` with `DATASETS_TO_RUN = ['DS9']`, `SMOKE_TEST = True` to verify GPU batching & inline `DS9_OOD`.
  3. Launch `DATASETS_TO_RUN = ['DS9']`, `SMOKE_TEST = False` via `Save Version` on Kaggle T4, then freeze `configs/preregistration.yaml` (`P0.4`) with Tamim & Shuvodwip before Phase 5 synthesis.

---

## 5. Copy-Paste Prompt to Start a New Chat Session
```text
Read GEMINI.md, experimentation/HANDOFF.md, and experimentation/task.md first.
Stay strictly inside Team 2 scope (never read, reference, or edit team3/ or root paper/main.tex) and maintain zero hallucination (never invent numbers, file outputs, or frozen thresholds).
Continue from the exact current milestone in experimentation/HANDOFF.md (Section 4) and update experimentation/task.md + experimentation/HANDOFF.md as tasks complete.
```

---

## 6. Session Close Update Checklist (For Human / Agent)
Before closing a long chat, update only:
1. **Section 3:** Newly created/modified scripts, verified test/run outputs, and resolved placeholders.
2. **Section 4:** Checked `[x]` tasks in `task.md` and the exact next pending sub-task (`P#.#`).
