# When the Camera Drifts, Not the Potatoes

Shift-aware quality-drift monitoring for vision-based tuber inspection (MEAI 502, Effat University).
Sarah Alzahrani · Amjaad Afana

A lot-level defect-rate chart built on a vision classifier watches the classifier, not the potatoes.
This repository tests whether a shift-aware monitor (M2) can tell a real product-quality drift
(label shift) from an imaging drift (covariate shift), against a naive chart (M0), a
misclassification-corrected chart (M1) and an oracle.

## Run order (Google Colab, T4 GPU)

| Step | Command | Output |
| --- | --- | --- |
| 1 Data | `python -m src.data.prepare` | `data/splits/*.csv`, `results/datasheet.md` |
| 2 Features | `python -m src.layer1.features` | hand-crafted features per domain (cache) |
| 3 Classical | `python -m src.layer1.classical` | `results/layer1_classical*.csv` |
| 4 Deep | `python -m src.layer1.deep --model mobilenetv2` (and `cnn_scratch`, `mobilenetv2_noaug`, `mnv2_emb_svm`) | `results/layer1_deep.csv` |
| 5 Cache | `python -m src.layer1.cache` | prediction + embedding cache, `results/layer1_shift.csv` |
| 6 Grid | `python -m src.layer2.run_grid --tier A` (then B, C) | `results/grid_*.csv` |
| 7 Tables/figures | `python -m src.analysis.make_tables` | `results/tables/*.tex`, `results/figures/*.pdf` |

`python -m pytest -q tests` checks the simulator, ARL0 calibration and the label-aware input test in under a minute.
`python -m src.layer2.run_grid --synthetic --quick` runs the whole monitoring layer on a synthetic cache.

All settings (seeds, splits, grid, ARL0, spot-check rule) live in `configs/config.yaml`.

## Data

- PotatoCare v2 (Mendeley 7vm7xskfg4, CC BY 4.0): main source, 3,905 images in 10 folders, grouped into six classes.
- Multi-view tuber dataset (Mendeley rgn2d2jb7f): natural imaging shift (concrete background, second phone).
- The Kaggle "potato-diseases-datasets" (Faria et al.) set is not used as an external test: 426 of its 450 images are byte-identical to PotatoCare images.

Images are not stored in this repository; `notebooks/colab_runner.ipynb` downloads them.
