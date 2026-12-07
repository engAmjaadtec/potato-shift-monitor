"""Fast checks of the simulator, calibration and the label-aware input test (synthetic cache, CPU, < 1 min)."""
import numpy as np

from src.layer2.monitors import M2Config, calibrate, run_m2, run_simple, PRODUCT
from src.layer2.metrics import evaluate
from src.layer2.pools import synthetic_pools
from src.layer2.simulator import Scenario, batch_phi_sums, gather, sample_streams

MC = {"batch_size_n": 50, "p0": 0.10, "ewma_lambda": 0.2, "calib_replicates": 400, "calib_length": 1500,
      "arl0": 200, "window_batches": 4}
POOLS = synthetic_pools(seed=1)
CAL = calibrate(POOLS["calib"], MC, seed=0)


def test_streams_follow_schedule():
    st = sample_streams(Scenario("step20", "none", "product_only"), POOLS["pool"], None, 200, 300, 50, 0.10, seed=3)
    pre = st.y.mean(2)[np.arange(300)[None] < st.tau_p[:, None]].mean()
    post = st.y.mean(2)[np.arange(300)[None] >= st.tau_p[:, None]].mean()
    assert abs(pre - 0.10) < 0.01 and abs(post - 0.30) < 0.01


def test_ewma_arl0_close_to_target():
    for m in ("M0", "M1", "Oracle"):
        assert 170 < CAL.achieved[(m, "ewma")] < 230, (m, CAL.achieved[(m, "ewma")])


def test_corrected_rate_unbiased_under_label_shift():
    st = sample_streams(Scenario("step10", "none", "product_only"), POOLS["pool"], None, 200, 300, 50, 0.10, seed=4)
    phat = gather(st, POOLS["pool"], None, "pred").mean(2)
    _, est1 = run_simple("M1", "ewma", CAL, phat, st.y.mean(2))
    assert abs((est1 - st.y.mean(2)).mean()) < 0.01        # M1 ~ unbiased
    assert abs((phat - st.y.mean(2)).mean()) > 0.01         # M0 biased by FPR(1-p) - (1-TPR)p


def test_label_aware_input_test_quiet_under_pure_label_shift():
    """The plain reference fires on a pure product drift; the label-aware one should fire much less."""
    st = sample_streams(Scenario("step20", "none", "product_only"), POOLS["pool"], None, 200, 300, 50, 0.10, seed=5)
    pred = gather(st, POOLS["pool"], None, "pred")
    phi = batch_phi_sums(st, POOLS["pool"], None)
    counts = {}
    for w in ("label", "plain"):
        causes, _, _ = run_m2(M2Config(weighting=w, k=0), CAL, st, (POOLS["pool"], None), phi, pred, 4)
        counts[w] = int((causes >= 2).sum())   # imaging or both claims
    assert counts["label"] < counts["plain"], counts


def test_m2_flags_imaging_drift():
    st = sample_streams(Scenario("none", "shifted", "imaging_only"), POOLS["pool"], POOLS["shifted"], 200, 300, 50, 0.10, seed=6)
    pred = gather(st, POOLS["pool"], POOLS["shifted"], "pred")
    phi = batch_phi_sums(st, POOLS["pool"], POOLS["shifted"])
    causes, est, _ = run_m2(M2Config(k=100), CAL, st, (POOLS["pool"], POOLS["shifted"]), phi, pred, 4)
    r = evaluate(causes, est, st, 100, attribute=True)
    assert r["conf_imaging_imaging"] > r["conf_imaging_product"]
