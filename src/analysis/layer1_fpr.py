"""False-positive rate on healthy tubers per classifier and image domain, from the prediction cache.

    python -m src.analysis.layer1_fpr

Writes results/layer1_fpr.csv (classifier, domain, fpr, n_healthy). The cache holds the predictions of the
first training seed, the same predictions that feed the monitoring streams. Fig. 1 reads this file and
results/layer1_shift.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import load_config

ROOT = Path(__file__).resolve().parents[2]
CLASSIFIERS = ["mobilenetv2", "cnn_scratch", "svm_rbf[color+texture]"]
DOMAINS = ["pool"] + [f"{c}-{s}" for c in ("gaussian_blur", "brightness") for s in (1, 2, 3)]


def main():
    cfg = load_config()
    rows = []
    for clf in CLASSIFIERS:
        pz = np.load(Path(cfg["paths"]["cache"]) / "preds" / f"{clf}.npz")
        for d in DOMAINS:
            yb = pz[f"{d}__yb"]
            pred = pz[f"{d}__prob6"].argmax(1) != 0
            healthy = yb == 0
            rows.append({"classifier": clf, "domain": d, "fpr": round(float(pred[healthy].mean()), 4), "n_healthy": int(healthy.sum())})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "layer1_fpr.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
