"""Factorial drift streams re-sampled from real (cached) images.

Product drift  = label shift: the share of defective tubers p_t rises; each class keeps its look.
Imaging drift  = covariate shift: from its change point, images come from a corrupted / natural domain.
Only the order and mix of images are simulated; every image and prediction is real.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.layer2.pools import Pool

PRODUCT = {"none": 0.0, "step5": 0.05, "step10": 0.10, "step20": 0.20, "ramp10": 0.10}
TIMINGS = ("in_control", "product_only", "imaging_only", "imaging_then_product", "simultaneous")


@dataclass
class Scenario:
    product: str = "none"          # none | step5 | step10 | step20 | ramp10
    imaging: str = "none"          # none | a domain name, e.g. brightness-3, natural_device
    timing: str = "in_control"

    @property
    def key(self) -> str:
        return f"{self.timing}|{self.product}|{self.imaging}"

    def validate(self):
        if self.timing == "in_control":
            assert self.product == "none" and self.imaging == "none"
        elif self.timing == "product_only":
            assert self.product != "none" and self.imaging == "none"
        elif self.timing == "imaging_only":
            assert self.product == "none" and self.imaging != "none"
        else:
            assert self.product != "none" and self.imaging != "none"
        return self


def valid_scenarios(products, imagings, timings) -> list[Scenario]:
    out = [Scenario()]
    for t in timings:
        for p in products:
            for i in imagings:
                try:
                    out.append(Scenario(p, i, t).validate())
                except AssertionError:
                    pass
    return out


@dataclass
class Streams:
    """All replicates of one scenario. Arrays are (R, T) unless noted."""
    idx: np.ndarray          # (R, T, n) image index inside the batch's domain pool
    y: np.ndarray            # (R, T, n) true binary label
    dom: np.ndarray          # (R, T) 0 = clean pool, 1 = drift domain
    p_true: np.ndarray       # (R, T) defect probability used to draw the batch
    tau_p: np.ndarray        # (R,) product change batch (large = never)
    tau_i: np.ndarray        # (R,) imaging change batch (large = never)

    @property
    def R(self):
        return self.idx.shape[0]

    @property
    def T(self):
        return self.idx.shape[1]

    @property
    def n(self):
        return self.idx.shape[2]


NEVER = 10**9


def schedule(sc: Scenario, R: int, T: int, p0: float, tau_range, gap: int, rng):
    tau = rng.integers(tau_range[0], tau_range[1] + 1, size=R)
    tau_p = np.full(R, NEVER)
    tau_i = np.full(R, NEVER)
    if sc.timing in ("product_only", "simultaneous"):
        tau_p = tau.copy()
    if sc.timing in ("imaging_only", "simultaneous", "imaging_then_product"):
        tau_i = tau.copy()
    if sc.timing == "imaging_then_product":
        tau_p = tau + gap
    t = np.arange(T)[None, :]
    rise = PRODUCT[sc.product]
    if sc.product == "ramp10":
        frac = np.clip((t - tau_p[:, None] + 1) / 50.0, 0, 1)
    else:
        frac = (t >= tau_p[:, None]).astype(float)
    p_true = p0 + rise * frac
    dom = (t >= tau_i[:, None]).astype(np.int8)
    return p_true, dom, tau_p, tau_i


def sample_streams(sc: Scenario, clean: Pool, drift: Pool | None, R: int, T: int, n: int, p0: float, tau_range=(50, 150), gap: int = 50, seed: int = 0) -> Streams:
    rng = np.random.default_rng(seed)
    p_true, dom, tau_p, tau_i = schedule(sc, R, T, p0, tau_range, gap, rng)
    y = (rng.random((R, T, n)) < p_true[..., None]).astype(np.int8)
    u = rng.random((R, T, n))
    idx = np.empty((R, T, n), dtype=np.int32)
    for d, pool in ((0, clean), (1, drift)):
        if pool is None:
            continue
        m = dom[..., None] == d
        mp, mn = m & (y == 1), m & (y == 0)
        idx[mp] = pool.pos[(u[mp] * len(pool.pos)).astype(np.int64)]
        idx[mn] = pool.neg[(u[mn] * len(pool.neg)).astype(np.int64)]
    return Streams(idx, y, dom, p_true, tau_p, tau_i)


def gather(streams: Streams, clean: Pool, drift: Pool | None, attr: str) -> np.ndarray:
    """Per-tuber values of a pool attribute ('pred', 'conf') with the batch's domain applied."""
    a0 = getattr(clean, attr)[np.minimum(streams.idx, len(getattr(clean, attr)) - 1)]
    if drift is None:
        return a0
    a1 = getattr(drift, attr)[np.minimum(streams.idx, len(getattr(drift, attr)) - 1)]
    return np.where(streams.dom[..., None] == 1, a1, a0)


def batch_phi_sums(streams: Streams, clean: Pool, drift: Pool | None, chunk: int | None = None, max_bytes: float = 2e8) -> np.ndarray:
    """(R, T, D) sum of phi over each batch, computed in replicate chunks to bound memory (~200 MB)."""
    R, T, n = streams.idx.shape
    D = clean.phi.shape[1]
    chunk = chunk or max(1, int(max_bytes // (T * n * D * 4)))
    out = np.empty((R, T, D), dtype=np.float32)
    for s in range(0, R, chunk):
        sl = slice(s, s + chunk)
        idx = streams.idx[sl]
        acc = clean.phi[np.minimum(idx, len(clean.phi) - 1)].sum(axis=2)
        if drift is not None:
            dmask = streams.dom[sl] == 1
            if dmask.any():
                acc[dmask] = drift.phi[np.minimum(idx[dmask], len(drift.phi) - 1)].sum(axis=1)
        out[sl] = acc
    return out
