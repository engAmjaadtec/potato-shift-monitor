"""The true cause of an attribution event depends only on the scenario, not on earlier alarms."""
import numpy as np

from src.layer2.metrics import evaluate
from src.layer2.monitors import BOTH, IMAGING, NONE, PRODUCT
from src.layer2.simulator import Streams


def _streams(R=2, T=200, n=10, tau_i=50, tau_p=100):
    z = np.zeros((R, T, n), int)
    return Streams(z, z, np.zeros((R, T), int), np.full((R, T), 0.1), np.full(R, tau_p), np.full(R, tau_i))


def test_truth_does_not_depend_on_earlier_alarms():
    st = _streams()
    a = np.zeros((2, 200), np.int8)
    b = a.copy()
    a[:, 60] = IMAGING          # monitor A flagged the imaging change
    a[:, 105] = PRODUCT         # ... then called the product change "product"
    b[:, 105] = PRODUCT         # monitor B missed the imaging change and called the product change "product"
    ra, rb = evaluate(a, np.zeros((2, 200)), st, 100, True), evaluate(b, np.zeros((2, 200)), st, 100, True)
    # event 2 (after tau_p) has truth "both" for both monitors, so its "product" claim is wrong in both
    assert ra["conf_both_product"] == rb["conf_both_product"] == 2
    # event 1: A said imaging (correct), B had no alarm before tau_p (missed)
    assert ra["conf_imaging_imaging"] == 2 and rb["conf_imaging_none"] == 2


def test_both_claim_without_imaging_drift_is_a_false_imaging_alarm():
    st = _streams(tau_i=10**9, tau_p=100)
    c = np.zeros((2, 200), np.int8)
    c[:, 30] = BOTH
    r = evaluate(c, np.zeros((2, 200)), st, 100, False)
    assert r["false_imaging_per100"] > 0


def test_confidence_intervals_contain_the_estimate():
    from src.layer2.metrics import wilson_ci

    rng = np.random.default_rng(1)
    R, T = 200, 300
    st = Streams(np.zeros((R, T, 5), int), np.zeros((R, T, 5), int), np.zeros((R, T), int), np.full((R, T), 0.1),
                 np.full(R, 150), np.full(R, 10**9))
    c = np.where(rng.random((R, T)) < 0.02, PRODUCT, NONE).astype(np.int8)
    out = evaluate(c, np.zeros((R, T)), st, 100, False)
    assert out["false_product_ci_low"] <= out["false_product_per100"] <= out["false_product_ci_high"]
    assert out["missed_ci_low"] <= out["missed_rate"] <= out["missed_ci_high"]
    lo, hi = wilson_ci(0, 500)
    assert lo < 1e-12 and 0 < hi < 0.01
