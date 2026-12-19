"""Run-length, false-alarm, delay, attribution and prevalence metrics for one scenario x monitor."""
from __future__ import annotations

import numpy as np

from src.layer2.monitors import BOTH, IMAGING, NONE, PRODUCT
from src.layer2.simulator import NEVER, Streams

TRUTH = {PRODUCT: "product", IMAGING: "imaging", BOTH: "both"}


def _first_at_or_after(mask: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Index of the first True at t >= start (per row), or -1."""
    R, T = mask.shape
    t = np.arange(T)[None, :]
    m = mask & (t >= start[:, None])
    hit = m.any(1)
    return np.where(hit, m.argmax(1), -1)


def evaluate(causes: np.ndarray, est: np.ndarray, st: Streams, max_delay: int, attribute: bool) -> dict:
    """causes (R,T) int8: 0 none, 1 product, 2 imaging, 3 both (M0/M1/Oracle only use 1)."""
    R, T = causes.shape
    t = np.arange(T)[None, :]
    prod_on = t >= st.tau_p[:, None]
    img_on = t >= st.tau_i[:, None]
    claims_prod = (causes == PRODUCT) | (causes == BOTH)
    claims_img = (causes == IMAGING) | (causes == BOTH)
    out = {}

    # false alarms per 100 batches: a product claim while no product drift is active,
    # or an imaging claim while no imaging drift is active
    off_p = ~prod_on
    out["false_product_per100"] = 100 * (claims_prod & off_p).sum() / max(off_p.sum(), 1)
    # 95% CI: resample whole streams (the 500 streams are independent; batches inside a stream are not)
    out["false_product_ci_low"], out["false_product_ci_high"] = _ratio_boot_ci(
        100 * (claims_prod & off_p).sum(1), off_p.sum(1))
    # an "imaging" or a "both" claim made while no imaging drift is active is a false imaging alarm
    false_img = claims_img & ~img_on
    out["false_imaging_per100"] = 100 * false_img.sum() / max((~img_on).sum(), 1)
    out["false_any_per100"] = 100 * ((claims_prod & off_p) | false_img).sum() / R / T
    in_ctrl = off_p & ~img_on
    out["in_control_alarms_per100"] = 100 * ((causes != NONE) & in_ctrl).sum() / max(in_ctrl.sum(), 1)

    # detection delay after a real product change (claims of product or both)
    has_p = st.tau_p < NEVER
    if has_p.any():
        first = _first_at_or_after(claims_prod[has_p], st.tau_p[has_p])
        delay = np.where(first >= 0, first - st.tau_p[has_p], np.inf)
        det = delay <= max_delay
        out["ced_batches"] = float(delay[det].mean()) if det.any() else np.nan
        out["ced_ci_low"], out["ced_ci_high"] = _boot_ci(delay[det])
        out["missed_rate"] = float(1 - det.mean())
        out["n_product_events"] = int(has_p.sum())
        out["missed_ci_low"], out["missed_ci_high"] = wilson_ci(int((~det).sum()), int(has_p.sum()))
        out["ced_tubers"] = out["ced_batches"] * st.n if det.any() else np.nan
    # prevalence error
    true_frac = st.y.mean(2)
    change = np.minimum(st.tau_p, st.tau_i)
    post = t >= np.where(change < NEVER, change, 0)[:, None]
    out["mae_all_pp"] = 100 * float(np.abs(est - true_frac).mean())
    out["mae_post_pp"] = 100 * float(np.abs(est - true_frac)[post].mean())

    # cause attribution. The true cause of an event depends only on the scenario, never on earlier alarms:
    #   event 1 starts at the first change t1 = min(tau_p, tau_i); its truth is the drift active at t1
    #   (product, imaging, or both when they start together). For imaging-then-product streams event 1
    #   ends when the product change starts, so one alarm is never scored twice.
    #   event 2 (imaging-then-product only) starts at tau_p; both drifts are then active, so its truth is "both".
    # The claimed cause is the first alarm of any kind inside the event's window (none if there is no alarm
    # within max_delay batches).
    events = []  # (truth, claimed)
    any_alarm = causes != NONE
    t1 = np.minimum(st.tau_p, st.tau_i)
    two = (st.tau_i < st.tau_p) & (st.tau_p < NEVER)
    for r in np.flatnonzero(t1 < NEVER):
        start = int(t1[r])
        end = min(int(st.tau_p[r]) if two[r] else T, start + max_delay + 1)
        hit = np.flatnonzero(any_alarm[r, start:end])
        claimed = int(causes[r, start + hit[0]]) if hit.size else NONE
        events.append((_truth(st, r, start), claimed))
    for r in np.flatnonzero(two):
        start = int(st.tau_p[r])
        end = min(T, start + max_delay + 1)
        hit = np.flatnonzero(any_alarm[r, start:end])
        claimed = int(causes[r, start + hit[0]]) if hit.size else NONE
        events.append((BOTH, claimed))
    if events:
        ev = np.array(events)
        alarmed = ev[:, 1] != NONE
        out["wrong_cause_rate"] = float((ev[alarmed, 0] != ev[alarmed, 1]).mean()) if alarmed.any() else np.nan
        if attribute:
            for tr in (PRODUCT, IMAGING, BOTH):
                for cl in (PRODUCT, IMAGING, BOTH, NONE):
                    out[f"conf_{TRUTH[tr]}_{'none' if cl == NONE else TRUTH[cl]}"] = int(((ev[:, 0] == tr) & (ev[:, 1] == cl)).sum())
            labels = [PRODUCT, IMAGING, BOTH]
            f1s = []
            for c in labels:
                tp = ((ev[:, 0] == c) & (ev[:, 1] == c)).sum()
                fp = ((ev[:, 0] != c) & (ev[:, 1] == c)).sum()
                fn = ((ev[:, 0] == c) & (ev[:, 1] != c)).sum()
                if (ev[:, 0] == c).any():
                    f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
            out["attribution_macro_f1"] = float(np.mean(f1s)) if f1s else np.nan
    return out


def _truth(st: Streams, r: int, a: int) -> int:
    p = a >= st.tau_p[r]
    i = a >= st.tau_i[r]
    return BOTH if (p and i) else PRODUCT if p else IMAGING if i else NONE


def _boot_ci(x: np.ndarray, B: int = 1000, seed: int = 0):
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _ratio_boot_ci(num: np.ndarray, den: np.ndarray, B: int = 1000, seed: int = 0):
    """Percentile CI of sum(num) / sum(den) when whole streams (rows) are resampled."""
    if len(num) < 2 or den.sum() == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(num), (B, len(num)))
    r = num[i].sum(1) / np.maximum(den[i].sum(1), 1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def wilson_ci(k: int, n: int, z: float = 1.959964):
    """Wilson score interval for a proportion k / n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))
