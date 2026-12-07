"""Classification metrics shared by classical and deep models."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, recall_score


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def summarize(probs: np.ndarray, y6: np.ndarray, y_bin: np.ndarray, healthy_index: int = 0) -> dict:
    """Six-class macro-F1 and ECE (rows with y6 >= 0), binary defect recall / F1 / FPR (all rows)."""
    pred6 = probs.argmax(1)
    pred_bin = (pred6 != healthy_index).astype(int)
    known = y6 >= 0
    out = {
        "macro_f1": float(f1_score(y6[known], pred6[known], average="macro")) if known.any() else np.nan,
        "defect_recall": float(recall_score(y_bin, pred_bin, zero_division=0)),
        "binary_f1": float(f1_score(y_bin, pred_bin, zero_division=0)),
        "fpr": float(((pred_bin == 1) & (y_bin == 0)).sum() / max((y_bin == 0).sum(), 1)),
        "ece": ece(probs[known], y6[known]) if known.any() else np.nan,
        "accuracy": float((pred6[known] == y6[known]).mean()) if known.any() else np.nan,
    }
    return out


def cost_weighted_error(y_bin, pred_bin, c_fn: float = 5.0, c_fp: float = 1.0) -> float:
    fn = ((pred_bin == 0) & (y_bin == 1)).sum()
    fp = ((pred_bin == 1) & (y_bin == 0)).sum()
    return float((c_fn * fn + c_fp * fp) / len(y_bin))
