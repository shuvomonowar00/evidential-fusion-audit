# Phase 3: Batch 1 Core Multi-View Execution (`DS1–DS4` + `Probe 3`)

* **Tracker:** [`../../task.md`](../../task.md) (`P3.1`–`P3.3`)
* **Launcher Notebooks:** [`../../notebooks/03_step3_4_run_tamim_ds1_ds4_ds8.ipynb`](../../notebooks/03_step3_4_run_tamim_ds1_ds4_ds8.ipynb) | [`../../notebooks/04_step3_4_run_shuvodwip_ds2_ds3_ds5.ipynb`](../../notebooks/04_step3_4_run_shuvodwip_ds2_ds3_ds5.ipynb)
* **Owners:** Tamim (`DS1, DS4 + Probe 3 DS1`) · Shuvodwip (`DS2, DS3 + Probe 3 DS3`)

## Planned Scripts in This Folder
1. `run_dataset.py`: Unified Kaggle T4 CLI driver running all `12` methods $\times$ `9` runs (`split seeds 42, 123, 999 × train seeds 0, 1, 2`) $\times$ `Clean + P1–P4` + `Liu 2D` + `Probes 1–3` (`TMC` heads for evidential rules; `B1` heads for softmax rules), writing `JSON + .npz` after every run.

## Exit Gate
* Complete `JSON + .npz` logs for `DS1–DS4` with zero missing cells.
