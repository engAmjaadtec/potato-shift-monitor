"""Monitors M0 (naive), M1 (corrected), M2 (shift-aware) and the Oracle, with fair ARL0 calibration.

All monitors see the same batches. Every chart is two-sided, reset to its centre after an alarm,
and its limit is set by in-control simulation on the calibration split so that ARL0 = target.
Cause codes: 0 no alarm, 1 product, 2 imaging, 3 both.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.layer2.pools import Pool
from src.layer2.simulator import Scenario, Streams, batch_phi_sums, gather, sample_streams

NONE, PRODUCT, IMAGING, BOTH = 0, 1, 2, 3
CAUSES = {NONE: "none", PRODUCT: "product", IMAGING: "imaging", BOTH: "both"}


# ------------------------------------------------------------------ charts
@dataclass
class Chart:
    kind: str            # "ewma" | "shewhart"
    lam: float
    c: float             # in-control centre
    s: float             # in-control sd of the per-batch statistic
    h: float             # limit in sd units

    @property
    def width(self) -> float:
        f = np.sqrt(self.lam / (2 - self.lam)) if self.kind == "ewma" else 1.0
        return self.h * self.s * f

    def run(self, x: np.ndarray) -> np.ndarray:
        """x (R, T) -> alarms (R, T) bool, with reset to centre after each alarm."""
        R, T = x.shape
        z = np.full(R, self.c)
        out = np.zeros((R, T), bool)
        w = self.width
        for t in range(T):
            z = self.lam * x[:, t] + (1 - self.lam) * z if self.kind == "ewma" else x[:, t]
            a = np.abs(z - self.c) > w
            out[:, t] = a
            z = np.where(a, self.c, z)
        return out


def arl_from_alarms(first_alarm: np.ndarray, L: int) -> float:
    """Censored-exponential MLE of the average run length: exposure / number of alarms."""
    rl = np.where(first_alarm >= 0, first_alarm + 1, L)
    k = (first_alarm >= 0).sum()
    return float(rl.sum() / max(k, 1))


def first_alarm(alarms: np.ndarray) -> np.ndarray:
    hit = alarms.any(1)
    return np.where(hit, alarms.argmax(1), -1)


def calibrate_chart(x_ic: np.ndarray, kind: str, lam: float, target: float, iters: int = 40) -> tuple[Chart, float]:
    c, s = float(x_ic.mean()), float(x_ic.std())
    if s == 0:
        s = 1e-6
    lo, hi = 0.5, 8.0
    L = x_ic.shape[1]
    best = None
    for _ in range(iters):
        h = (lo + hi) / 2
        ch = Chart(kind, lam, c, s, h)
        arl = arl_from_alarms(first_alarm(ch.run_until_first(x_ic)), L)
        best = (ch, arl)
        if arl < target:
            lo = h
        else:
            hi = h
        if hi - lo < 1e-3:
            break
    return best


def _run_until_first(self: Chart, x: np.ndarray) -> np.ndarray:
    """Like run() but stops each replicate at its first alarm (enough for run lengths; faster)."""
    R, T = x.shape
    z = np.full(R, self.c)
    out = np.zeros((R, T), bool)
    alive = np.ones(R, bool)
    w = self.width
    for t in range(T):
        z = self.lam * x[:, t] + (1 - self.lam) * z if self.kind == "ewma" else x[:, t]
        a = alive & (np.abs(z - self.c) > w)
        out[:, t] = a
        alive &= ~a
        if not alive.any():
            break
    return out


Chart.run_until_first = _run_until_first


# ------------------------------------------------------------------ calibration (per classifier)
@dataclass
class Calibration:
    tpr: float
    fpr: float
    p0: float
    n: int
    charts: dict = field(default_factory=dict)       # (monitor, kind) -> Chart
    achieved: dict = field(default_factory=dict)     # (monitor, kind) -> ARL0 achieved
    mu0: np.ndarray | None = None                    # mean phi of healthy calib images
    mu1: np.ndarray | None = None                    # mean phi of defective calib images
    f0: np.ndarray | None = None                     # mean confidence-histogram (KS) per class
    f1: np.ndarray | None = None
    input_g: dict = field(default_factory=dict)      # (test, weighting) -> threshold
    rate_sd_batch: float = 0.0                       # in-control sd of the per-batch corrected rate


def corrected(phat, tpr, fpr):
    return np.clip((phat - fpr) / max(tpr - fpr, 1e-3), 0.0, 1.0)


def conf_hist(conf: np.ndarray, bins: int = 20) -> np.ndarray:
    """One-hot bin membership for confidences in [0, 1] -> (..., bins)."""
    b = np.minimum((conf * bins).astype(np.int64), bins - 1)
    return np.eye(bins, dtype=np.float32)[b]


def calibrate(calib: Pool, mcfg: dict, seed: int = 0) -> Calibration:
    rng = np.random.default_rng(seed)
    n, p0, lam = mcfg["batch_size_n"], mcfg["p0"], mcfg["ewma_lambda"]
    R, L = mcfg["calib_replicates"], mcfg["calib_length"]
    target = mcfg["arl0"]
    cal = Calibration(calib.tpr, calib.fpr, p0, n)
    q = p0 * cal.tpr + (1 - p0) * cal.fpr
    d = rng.binomial(n, q, size=(R, L)) / n                       # exact for sampling with replacement
    truth = rng.binomial(n, p0, size=(R, L)) / n
    xs = {"M0": d, "M1": corrected(d, cal.tpr, cal.fpr), "Oracle": truth}
    cal.rate_sd_batch = float(xs["M1"].std())
    for kind in ("ewma", "shewhart"):
        for m, x in xs.items():
            ch, arl = calibrate_chart(x, kind, lam, target)
            cal.charts[(m, kind)], cal.achieved[(m, kind)] = ch, arl
        # M2's rate component gets half the false-alarm budget (ARL 2*target); its input test the other half
        ch, arl = calibrate_chart(xs["M1"], kind, lam, 2 * target)
        cal.charts[("M2rate", kind)], cal.achieved[("M2rate", kind)] = ch, arl

    # reference statistics for the input tests
    cal.mu0 = calib.phi[calib.neg].mean(0)
    cal.mu1 = calib.phi[calib.pos].mean(0)
    H = conf_hist(calib.conf)
    cal.f0, cal.f1 = H[calib.neg].mean(0), H[calib.pos].mean(0)

    # input-test thresholds from in-control streams re-sampled from the calibration split
    Rin, Lin = max(100, R // 10), min(L, 1500)
    st = sample_streams(Scenario(), calib, None, Rin, Lin, n, p0, seed=seed + 1)
    feats = {"mmd": batch_phi_sums(st, calib, None), "ks": conf_hist(gather(st, calib, None, "conf")).sum(2)}
    phat = gather(st, calib, None, "pred").mean(2)
    pt = corrected(phat, cal.tpr, cal.fpr)
    W = mcfg["window_batches"]
    for test in ("mmd", "ks"):
        for weighting in ("label", "plain"):
            S = input_stat_series(feats[test], pt, n, W, cal, test, weighting)
            cal.input_g[(test, weighting)] = threshold_for_arl(S, 2 * target, W)
    return cal


def input_stat_series(v, pt, n, W, cal, test, weighting):
    """In-control statistic for every window (no re-baselining). v (R, T, F), pt (R, T)."""
    cs = np.cumsum(v, axis=1)
    win = cs.copy()
    win[:, W:] = cs[:, W:] - cs[:, :-W]
    m = win / (W * n)
    pcs = np.cumsum(pt, axis=1)
    pw = pcs.copy()
    pw[:, W:] = pcs[:, W:] - pcs[:, :-W]
    pw = pw / W
    a0, a1 = (cal.mu0, cal.mu1) if test == "mmd" else (cal.f0, cal.f1)
    p = pw if weighting == "label" else np.full_like(pw, cal.p0)
    ref = a0[None, None, :] + p[..., None] * (a1 - a0)[None, None, :]
    S = stat(m - ref, test)
    S[:, : W - 1] = -np.inf  # window not full yet
    return S


def stat(diff, test):
    if test == "mmd":
        return (diff**2).sum(-1)
    return np.abs(np.cumsum(diff, axis=-1)).max(-1)


def threshold_for_arl(S: np.ndarray, target: float, W: int) -> float:
    L = S.shape[1]
    lo, hi = float(np.nanmin(S[:, W:])), float(S.max()) * 2 + 1e-9
    for _ in range(60):
        g = (lo + hi) / 2
        arl = arl_from_alarms(first_alarm(S > g), L)
        if arl < target:
            lo = g
        else:
            hi = g
    return hi


# ------------------------------------------------------------------ simple monitors
def run_simple(monitor: str, kind: str, cal: Calibration, phat: np.ndarray, ptrue: np.ndarray):
    """M0, M1, Oracle -> (alarms bool (R,T), defect-rate estimate (R,T))."""
    if monitor == "M0":
        x = phat
    elif monitor == "M1":
        x = corrected(phat, cal.tpr, cal.fpr)
    else:
        x = ptrue
    return cal.charts[(monitor, kind)].run(x), x


# ------------------------------------------------------------------ M2
@dataclass
class M2Config:
    kind: str = "ewma"
    test: str = "mmd"            # mmd | ks
    weighting: str = "label"     # label (reference re-weighted by the corrected rate) | plain
    k: int = 50                  # spot-check size; 0 = no spot-check (ablation)
    min_per_class: int = 5
    jmin: float = 0.0            # post-hoc rule: if the spot-check shows TPR - FPR < jmin, declare the classifier
                                 # unreliable (cause = imaging) and suspend product alarms until a later
                                 # spot-check restores TPR - FPR >= jmin. 0 = off (pre-registered M2).

    @property
    def name(self):
        tag = f"M2[{self.test},{self.weighting},k={self.k}]"
        return tag if self.jmin <= 0 else tag[:-1] + f",J>={self.jmin}]"


def run_m2(cfgm: M2Config, cal: Calibration, streams: Streams, pools: tuple[Pool, Pool | None], feats: np.ndarray, pred: np.ndarray, W: int, seed: int = 0,
           info: dict | None = None):
    """Vectorised over replicates, sequential over batches.

    feats (R, T, F): per-batch sum of phi (mmd) or of confidence one-hots (ks).
    pred  (R, T, n): classifier decisions per tuber.
    Returns causes (R, T) int8, rate estimate (R, T), inconclusive spot-checks count.
    If ``info`` is a dict it receives: n_spotchecks (all spot-checks, conclusive or not) and
    suspended (R, T) bool, True where product alarms are switched off by the camera-health rule.
    """
    rng = np.random.default_rng(seed + 7)
    R, T, n = pred.shape
    chart = cal.charts[("M2rate", cfgm.kind)]
    g = cal.input_g[(cfgm.test, cfgm.weighting)]
    a0, a1 = (cal.mu0, cal.mu1) if cfgm.test == "mmd" else (cal.f0, cal.f1)
    b = a1 - a0
    F = feats.shape[2]
    tpr = np.full(R, cal.tpr)
    fpr = np.full(R, cal.fpr)
    delta = np.zeros((R, F), np.float32)
    z = np.full(R, chart.c)
    w_chart = chart.width
    ring_v = np.zeros((R, W, F), np.float32)
    ring_p = np.zeros((R, W), np.float32)
    ring_ph = np.zeros((R, W), np.float32)
    cnt = np.zeros(R, int)
    suspended = np.zeros(R, bool)
    causes = np.zeros((R, T), np.int8)
    est = np.zeros((R, T), np.float32)
    inconclusive = 0
    n_checks = 0
    susp_mask = np.zeros((R, T), bool)
    both_limit = 3 * cal.rate_sd_batch / np.sqrt(W)  # pre-registered rule for "both"
    phat_all = pred.mean(2)
    for t in range(T):
        ph = phat_all[:, t]
        pt = np.clip((ph - fpr) / np.maximum(tpr - fpr, 1e-3), 0, 1)
        est[:, t] = pt
        slot = t % W
        ring_v[:, slot] = feats[:, t] / n
        ring_p[:, slot] = pt
        ring_ph[:, slot] = ph
        cnt += 1
        z = chart.lam * pt + (1 - chart.lam) * z if chart.kind == "ewma" else pt
        rate_alarm = np.abs(z - chart.c) > w_chart
        full = cnt >= W
        m = ring_v.mean(1)
        pw = ring_p.mean(1) if cfgm.weighting == "label" else np.full(R, cal.p0)
        ref = a0[None] + pw[:, None] * b[None] + delta
        S = stat(m - ref, cfgm.test)
        input_alarm = full & (S > g)
        # --- input alarm: spot-check, recalibrate, attribute
        for r in np.flatnonzero(input_alarm):
            cause = IMAGING
            phw = ring_ph[r].mean()
            if cfgm.k > 0:
                n_checks += 1
                dom = streams.dom[r, t]
                pool = pools[dom] if pools[dom] is not None else pools[0]
                ys = rng.random(cfgm.k) < streams.p_true[r, t]
                npos, nneg = int(ys.sum()), int((~ys).sum())
                if npos >= cfgm.min_per_class and nneg >= cfgm.min_per_class:
                    ip = pool.pos[rng.integers(0, len(pool.pos), npos)]
                    ineg = pool.neg[rng.integers(0, len(pool.neg), nneg)]
                    tpr[r], fpr[r] = pool.pred[ip].mean(), pool.pred[ineg].mean()
                    if cfgm.jmin > 0:
                        suspended[r] = (tpr[r] - fpr[r]) < cfgm.jmin
                else:
                    inconclusive += 1
            p_new = float(np.clip((phw - fpr[r]) / max(tpr[r] - fpr[r], 1e-3), 0, 1))
            if abs(p_new - chart.c) > both_limit and not suspended[r]:
                cause = BOTH
            causes[r, t] = cause
            pref = p_new if cfgm.weighting == "label" else cal.p0
            delta[r] = m[r] - (a0 + pref * b)          # re-baseline the input reference
            cnt[r] = 0
            ring_v[r] = 0
            ring_p[r] = 0
            ring_ph[r] = 0
            z[r] = chart.c
        # --- rate alarm without input alarm: product
        prod = rate_alarm & ~input_alarm & ~suspended
        causes[prod, t] = PRODUCT
        z = np.where(prod | (rate_alarm & suspended), chart.c, z)
        susp_mask[:, t] = suspended
    if info is not None:
        info["n_spotchecks"] = n_checks
        info["suspended"] = susp_mask
    return causes, est, inconclusive


# ------------------------------------------------------------------ labelled-only baseline
def calibrate_label_chart(m: int, p0: float, kind: str, lam: float, target: float, R: int, L: int, seed: int = 0):
    """Chart on the defect proportion of m hand-labelled tubers per batch (no classifier at all)."""
    rng = np.random.default_rng(seed + 31)
    x_ic = rng.binomial(m, p0, (R, L)) / m
    return calibrate_chart(x_ic, kind, lam, target)


def run_label_only(chart: Chart, y: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """y (R, T, n) true labels; the first m tubers of every batch are labelled by hand."""
    x = y[:, :, :m].mean(2)
    return chart.run(x), x
