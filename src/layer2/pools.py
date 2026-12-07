"""Domain pools read from the prediction cache, and a synthetic cache for tests.

A pool holds, for every image of one domain:
    yb    true binary label (1 = any defect)
    pred  classifier's binary decision (argmax != Healthy)
    conf  calibrated max-softmax confidence
    phi   random-Fourier-feature map of the MobileNetV2 embedding (shared by all classifiers)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Pool:
    name: str
    yb: np.ndarray
    pred: np.ndarray
    conf: np.ndarray
    phi: np.ndarray

    def __post_init__(self):
        self.yb = self.yb.astype(np.int8)
        self.pred = self.pred.astype(np.int8)
        self.conf = self.conf.astype(np.float32)
        self.phi = self.phi.astype(np.float32)
        self.pos = np.flatnonzero(self.yb == 1)
        self.neg = np.flatnonzero(self.yb == 0)
        if len(self.pos) == 0 or len(self.neg) == 0:
            raise ValueError(f"pool {self.name} needs both healthy and defective images")

    @property
    def tpr(self) -> float:
        return float(self.pred[self.pos].mean())

    @property
    def fpr(self) -> float:
        return float(self.pred[self.neg].mean())


def load_pools(cfg, classifier: str, domains: list[str]) -> dict[str, Pool]:
    cache = Path(cfg["paths"]["cache"])
    pz = np.load(cache / "preds" / f"{classifier}.npz")
    ez = np.load(cache / "embed" / "rff.npz")
    pools = {}
    for d in domains:
        prob = pz[f"{d}__prob6"].astype(np.float32)
        pools[d] = Pool(d, pz[f"{d}__yb"], (prob.argmax(1) != 0).astype(np.int8), prob.max(1), ez[f"{d}__phi"])
    return pools


def synthetic_pools(seed: int = 0, n_img: int = 3000, dim: int = 128, clean=(0.90, 0.05), shifted=(0.80, 0.14), shift_size: float = 0.6) -> dict[str, Pool]:
    """Fake cache with known error rates: 'calib' and 'pool' clean, 'shifted' = imaging drift."""
    rng = np.random.default_rng(seed)
    mu0 = rng.normal(0, 1, dim) / np.sqrt(dim)
    mu1 = mu0 + rng.normal(0, 1, dim) / np.sqrt(dim) * 1.5
    offset = rng.normal(0, 1, dim) / np.sqrt(dim) * shift_size

    def make(name, rates, off):
        yb = (rng.random(n_img) < 0.35).astype(int)
        tpr, fpr = rates
        pred = np.where(yb == 1, rng.random(n_img) < tpr, rng.random(n_img) < fpr).astype(int)
        conf = np.clip(0.6 + 0.35 * rng.random(n_img) - 0.2 * (pred != yb), 0.2, 1.0)
        phi = np.where(yb[:, None] == 1, mu1, mu0) + off + rng.normal(0, 1, (n_img, dim)) * 0.5 / np.sqrt(dim)
        return Pool(name, yb, pred, conf, phi)

    return {"calib": make("calib", clean, 0), "pool": make("pool", clean, 0), "shifted": make("shifted", shifted, offset)}
