# Phase 4: Batch 2 Full Suite (`DS5–DS9` + `Probe 4`)

* **Tracker:** [`../../task.md`](../../task.md) (`P4.1`–`P4.4`)
* **Launcher Notebooks:** Notebooks `03`, `04`, & [`../../notebooks/05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb`](../../notebooks/05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb)
* **Owners:** Tamim (`DS8`) · Shuvodwip (`DS5 + Probe 4 DS1, DS5`) · Shuvo (`DS6, DS7, DS9 LUMA`)

## Planned Scripts in This Folder
1. `run_probe4.py`: Subsampled MLP retraining (`25%, 50%, 100%`) on `DS1` and `DS5`.
2. `run_luma_ood.py`: Evaluate `DS9 (LUMA)` `3,859` OOD instances alongside the `25,200` ID split protocol.

## Exit Gate
* Complete `JSON + .npz` outputs for all `9` datasets (`DS1–DS9`) and `Probes 1–4` from the exact same committed repository hash (`>= 6`-dataset statistical fallback secured once `DS5–DS6` pass).
