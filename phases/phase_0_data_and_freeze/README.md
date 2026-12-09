# Phase 0: Data Verification, Frozen LUMA Extraction & Pre-Registration Lock

* **Tracker:** [`../../task.md`](../../task.md) (`P0.1`–`P0.4`)
* **Launcher Notebook:** [`../../notebooks/00_step0_data_verify_and_luma.ipynb`](../../notebooks/00_step0_data_verify_and_luma.ipynb)
* **Owners:** All + Mentor (`Shuvo` leads `DS9 LUMA` frozen extraction)

## Planned Scripts in This Folder
1. `verify_datasets.py`: Verify `DS1–DS8` on-disk $(N, K, V, d_v)$, confirm `Scene15 = 119d` (`20/59/40`, no `605d` `LandUse-21` swap) and `Caltech-20 = 2,386`, log SHA-256 checksums & source URLs.
2. `extract_luma_frozen.py`: Extract once-frozen `ResNet/CNN`, `Wav2Vec`, `BERT` embeddings on `DS9 LUMA` (`25,200` ID + `3,859` OOD held separate).
3. `generate_splits.py`: Commit stratified `60% train / 10% val_tune / 10% val_cal / 20% test` indices for split seeds `42, 123, 999`.

## Exit Gate
* Private Kaggle Dataset uploaded; `splits/` committed; `configs/preregistration.yaml` frozen and signed off in `HANDOFF.md` & `main.tex`.
