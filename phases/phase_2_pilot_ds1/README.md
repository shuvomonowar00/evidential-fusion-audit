# Phase 2: Shared `src/` Implementation & `DS1` Full 12-Method Pilot

* **Tracker:** [`../../task.md`](../../task.md) (`P2.1`–`P2.4`)
* **Launcher Notebook:** [`../../notebooks/02_step2_pilot_ds1_12methods.ipynb`](../../notebooks/02_step2_pilot_ds1_12methods.ipynb)
* **Owner:** Tamim + All

## Planned Scripts in This Folder
1. `run_ds1_pilot.py`: Run all `12` methods (`5` evidential [defaults + 50 Optuna on `val_tune`] + `4` trained baselines + `3` post-hoc `B1` wrappers [`B1-PV` on `val_tune`, `B4` on `10% val_cal`, `B5`]) $\times$ `9` runs (`split seeds 42, 123, 999 × train seeds 0, 1, 2`) $\times$ `Clean + P1–P4` (aux `seed 100` for `P4`) + `Liu 2D` + `Probes 1–3` on `DS1`.

## Exit Gate
* `TMUR` public code verified runnable; `JSON + .npz` schema validated; Kaggle T4 wall-clock hours timed; `requirements.txt` versions pinned.
