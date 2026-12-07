"""Error analysis + McNemar tests on the held-out stream pool (from the prediction cache).

    python -m src.analysis.error_analysis
Writes results/tables/T_confusion_*.csv, results/tables/T_mcnemar.csv, results/tables/T_per_class_f1.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score

from src.utils import ensure_dir, load_config


def mcnemar(a_correct: np.ndarray, b_correct: np.ndarray) -> tuple[int, int, float]:
    b = int((a_correct & ~b_correct).sum())
    c = int((~a_correct & b_correct).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, float(p)


def main():
    cfg = load_config()
    classes = cfg["data"]["classes"]
    cache = Path(cfg["paths"]["cache"]) / "preds"
    out = ensure_dir(Path(cfg["paths"]["results"]) / "tables")
    preds = {p.stem: np.load(p) for p in sorted(cache.glob("*.npz"))}
    y = next(iter(preds.values()))["pool__y6"]
    rows, f1rows = [], []
    correct = {}
    for name, z in preds.items():
        pred = z["pool__prob6"].astype(np.float32).argmax(1)
        correct[name] = pred == y
        cm = confusion_matrix(y, pred, labels=range(len(classes)))
        pd.DataFrame(cm, index=[f"true {c}" for c in classes], columns=classes).to_csv(out / f"T_confusion_{name}.csv")
        f1 = f1_score(y, pred, labels=range(len(classes)), average=None, zero_division=0)
        f1rows.append({"classifier": name, **{c: round(v, 3) for c, v in zip(classes, f1)}})
        off = cm.copy()
        np.fill_diagonal(off, 0)
        i, j = np.unravel_index(off.argmax(), off.shape)
        print(f"{name}: accuracy {correct[name].mean():.3f}; most frequent confusion {classes[i]} -> {classes[j]} ({off[i, j]} images)")
    names = list(correct)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            n01, n10, p = mcnemar(correct[names[a]], correct[names[b]])
            rows.append({"A": names[a], "B": names[b], "A right, B wrong": n01, "A wrong, B right": n10, "p": p})
    pd.DataFrame(rows).to_csv(out / "T_mcnemar.csv", index=False)
    pd.DataFrame(f1rows).to_csv(out / "T_per_class_f1.csv", index=False)
    print(pd.DataFrame(f1rows).to_string(index=False))
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
