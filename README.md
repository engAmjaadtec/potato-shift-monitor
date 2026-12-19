# When the Camera Drifts, Not the Potatoes

Shift-aware quality-drift monitoring for vision-based tuber inspection (MEAI 502, Effat University).
Amjaad Afana · Sarah Alzahrani

A lot-level defect-rate chart built on a vision classifier watches the classifier, not the potatoes.
This repository tests whether a shift-aware monitor (M2) can tell a real product-quality drift
(label shift) from an imaging drift (covariate shift), against a naive chart (M0), a
misclassification-corrected chart (M1), a chart on a few hand-labelled tubers per batch, and an oracle.

**Main lesson.** A change in the images can give false alarms about the potatoes. Pausing the monitor when the
camera looks unreliable removes these alarms but misses most real defect rises. A small hand-labelled sample per
batch avoids both errors but is two to three times slower.

Slides: https://engamjaadtec.github.io/potato-shift-monitor/slides.html (arrow keys to move, F for full screen) · Video (87 s): https://engamjaadtec.github.io/potato-shift-monitor/The_False_Alarm_87s.mp4 · Paper: https://engamjaadtec.github.io/potato-shift-monitor/paper.pdf

## Main results (EWMA, MobileNetV2, ARL0 = 200, 500 streams per row)

| | M0 = M1 | M2 (planned) | M2 + camera rule | Labels only, m = 10 | Oracle (not usable) |
| --- | --- | --- | --- | --- | --- |
| False alarms / 100 batches, no drift | 1.18 | 0.94 | 0.55 | 0.48 | 0.53 |
| False alarms / 100 batches, blur and cross-dataset shifts | 66–68 | 28–33 | 0.56–0.81 | 0.46–0.50 | 0.52–0.53 |
| Missed rises starting with the image change | 0% | 0% | 72–81% | 0.1% | 0% |
| Delay, +10-point rise (batches) | 1.3 | 2.2 | 2.2 | 6.4 | 1.7 |
| Labelled tubers / 100 batches | 0 | 388 | 868 | 1,000 | – |

Every monitoring number has a 95% confidence interval in `results/tables/monitoring_summary.csv` (built by
`python -m src.analysis.monitoring_summary` from the v3 runs, which repeat v2 with the same seeds and add the CIs);
`src/analysis/figures_p5.py` reads all figure numbers from results files. All tables are in `results/tables/` (R1–R4 were added after the P4 review; the attribution metric was corrected,
see `src/layer2/metrics.py` and `tests/test_metrics.py`). The paper sources are in `paper/` (`final_paper_p5.tex`).

## Run order (Google Colab, T4 GPU)

| Step | Command | Output |
| --- | --- | --- |
| 1 Data | `python -m src.data.prepare` | `data/splits/*.csv`, `results/datasheet.md` |
| 2 Features | `python -m src.layer1.features` | hand-crafted features per domain (cache) |
| 3 Classical | `python -m src.layer1.classical` | `results/layer1_classical*.csv` |
| 4 Deep | `python -m src.layer1.deep --model mobilenetv2` (and `cnn_scratch`, `mobilenetv2_noaug`, `mnv2_emb_svm`) | `results/layer1_deep.csv` |
| 5 Cache | `python -m src.layer1.cache` | prediction + embedding cache, `results/layer1_shift.csv` |
| 6 Grid | `python -m src.layer2.run_grid --tier A` (then B, C, D); for the CIs: `--tier B --classifiers mobilenetv2 --suffix v3` with and without `--jmin_only` | `results/grid_*_v2/*.csv` |
| 7 Tables | `python -m src.analysis.make_tables`, `python -m src.analysis.revision_tables`, `python -m src.analysis.monitoring_summary --suffix v3`, `python -m src.analysis.layer1_fpr` | `results/tables/*.csv`, `*.tex` |
| 8 Figures and site | `python -m src.analysis.figures_p5` and `python -m src.analysis.make_site` | `results/figures/*.pdf`, `docs/` |

`python -m pytest -q tests` checks the simulator, ARL0 calibration and the label-aware input test in under a minute.
`python -m src.layer2.run_grid --synthetic --quick` runs the whole monitoring layer on a synthetic cache.

All settings (seeds, splits, grid, ARL0, spot-check rule) live in `configs/config.yaml`.

## Data

- PotatoCare v2 (Mendeley 7vm7xskfg4, CC BY 4.0): main source, 3,905 images in 10 folders, grouped into six classes.
- Multi-view tuber dataset (Mendeley rgn2d2jb7f, CC BY 4.0): cross-dataset shift (concrete background, second phone); test only.
- The Kaggle "potato-diseases-datasets" (Faria et al.) set is not used as an external test: 426 of its 450 images are byte-identical to PotatoCare images.

Images are not stored in this repository; `notebooks/colab_runner.ipynb` downloads them.
