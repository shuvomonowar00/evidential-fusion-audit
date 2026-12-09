# Phase 5: Centralized Aggregation & Statistical Synthesis

* **Tracker:** [`../../task.md`](../../task.md) (`P5.1`–`P5.3`)
* **Launcher Notebook:** [`../../notebooks/06_step5_6_aggregate_stats_and_plots.ipynb`](../../notebooks/06_step5_6_aggregate_stats_and_plots.ipynb)
* **Owner:** Shuvo + All

## Planned Scripts in This Folder
1. `aggregate_logs.py`: Merge all 3 teammates' `JSON + .npz` outputs and validate zero missing `(dataset, method, protocol, split, train_seed)` tuples.
2. `run_demsar_and_bootstrap.py`: Pre-registered Friedman + Holm-Wilcoxon ($\le 6$ named pairs/RQ across `DS1–DS8`), 1,000-fold paired bootstrap CIs, Kendall $\tau$/Spearman $\rho_s$, `R_80`/`AURC`, plus separate `DS9 LUMA` OOD summary.
3. `generate_exploratory_probes.py`: Generate `Liu 2D` and `Probes 1–4` tables/plots (tagged **exploratory**).

## Exit Gate
* All confirmatory and exploratory statistical outputs validated without missing cells.
