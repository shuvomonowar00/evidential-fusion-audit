# Phase 1: Unchanged Author Code Reproduction & `TMC` Conflict Audit (`DS1`)

* **Tracker:** [`../../task.md`](../../task.md) (`P1.1`–`P1.3`)
* **Launcher Notebook:** [`../../notebooks/01_step1_reproduce_tmc_rcml_ds1.ipynb`](../../notebooks/01_step1_reproduce_tmc_rcml_ds1.ipynb)
* **Owner:** Tamim + All

## Planned Scripts in This Folder
1. `inspect_tmc_conflict.py`: Inspect how `Han-Zongbo/TMC` implements noise/conflict vs. `jiajunsi/RCML` `data.py` `addConflict()`.
2. `run_tmc_rcml_unchanged_ds1.py`: Run `TMC` (`A1`) and `RCML` (`A4`) unchanged (authors' defaults, splits, and repo normalization) on `DS1 (Handwritten)`.

## Exit Gate
* Reproduced vs. published numbers + paper-vs-code differences + `TMC` conflict findings logged in `information-fusion/HANDOFF.md`.
