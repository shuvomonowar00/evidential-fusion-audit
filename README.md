# Team 2 Experimentation Workspace (`experimentation/`)

This directory hosts Team 2's shared codebase, experiment configurations, deterministic data splits, chronological phase runners, Kaggle/Colab launcher notebooks, and aggregated results.

## Architecture Rule (Zero Code Duplication)
* **`configs/`**: Holds [`datasets.yaml`](./configs/datasets.yaml), [`search_space.yaml`](./configs/search_space.yaml), [`protocols.yaml`](./configs/protocols.yaml), [`preregistration.yaml`](./configs/preregistration.yaml), and [`environment.yaml`](./configs/environment.yaml) (`kaggle`, `colab`, `local` profiles).
* **`src/`**: Single source of truth for runtime resolution (`src/utils/env.py` — `ENV_MODE = "auto" | "kaggle" | "colab" | "local"`), loaders, train-only scalers, evidential & baseline models, `P1–P4` conflict protocols, `Liu 2D`, `Probes 1–4`, and Demšar/bootstrap evaluation.
* **`phases/`**: Chronological stage drivers (`phase_0` to `phase_6`) importing `src/` cleanly.
* **`notebooks/`**: Standard 6-section Kaggle / Colab / Local `.ipynb` launchers (`00..06`) that auto-detect or select `ENV_MODE`, resolve `configs/environment.yaml`, log the active git commit hash, and execute `phases/` scripts.
* **`task.md`**: Live operational checklist tracking every sub-task (`P0.1` $\rightarrow$ `P6.3`) with owner and pass gate.
* **`HANDOFF.md`**: Token-optimized session snapshot and copy-paste starter prompt for starting fresh chat sessions cleanly.

## Authoritative Planning Specs
* Operational Rules: [`../team_work/team2_execution_setup.md`](../team_work/team2_execution_setup.md)
* Full Architecture & Roadmap: [`../candidate_pipelines/recommended_final_pipeline_the_diagnostic_audit_architecture.md`](../candidate_pipelines/recommended_final_pipeline_the_diagnostic_audit_architecture.md)
* Datasets: [`../dataset_selection/Selected_Datasets_Shortlist.md`](../dataset_selection/Selected_Datasets_Shortlist.md)
* Models & Matrix: [`../model_selection/Model_and_Training_Architecture_Plan.md`](../model_selection/Model_and_Training_Architecture_Plan.md)
