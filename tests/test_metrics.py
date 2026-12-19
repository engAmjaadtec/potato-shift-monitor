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
