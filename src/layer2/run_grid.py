"""Run the experimental grid from the prediction cache (CPU only).

    python -m src.layer2.run_grid --tier A            # core tables T3, T4, F3, F4
    python -m src.layer2.run_grid --tier B
    python -m src.layer2.run_grid --tier C
    python -m src.layer2.run_grid --synthetic --quick # self-test without any real data

Every (scenario, classifier) cell is appended to results/grid_<tier>.csv as soon as it finishes;
a re-run skips cells already present, so a dropped Colab session loses nothing.
"""
from __future__ import annotations

import argparse
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.layer2.metrics import evaluate
from src.layer2.monitors import M2Config, calibrate, calibrate_label_chart, conf_hist, run_label_only, run_m2, run_simple, PRODUCT
from src.layer2.pools import load_pools, synthetic_pools
from src.layer2.simulator import batch_phi_sums, gather, sample_streams, valid_scenarios
from src.utils import ensure_dir, load_config, log, save_json


def m2_variants(main_k: int, ks: list[int]) -> list[M2Config]:
    v = [M2Config(kind="ewma", k=main_k), M2Config(kind="shewhart", k=main_k)]
    v += [M2Config(kind="ewma", k=k) for k in ks if k != main_k]
    v += [
        M2Config(kind="ewma", k=main_k, weighting="plain"),   # ablation: reference not re-weighted
        M2Config(kind="ewma", k=main_k, test="ks"),           # ablation: cheap KS on confidence
        M2Config(kind="ewma", k=0),                           # ablation: no spot-check recalibration
    ]
    return v


def resolve_tier(cfg, tier: str, all_imaging: list[str]):
    g = cfg["grid"]
    spec = g["tiers"][tier]
    imaging = all_imaging if spec["imaging"] == "all" else g[spec["imaging"]]
    return spec["classifiers"], spec["product"], [i for i in imaging if i != "none"]


def scenario_seed(key: str, base: int) -> int:
    return (zlib.crc32(key.encode()) + base) % (2**31)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--tier", default="A")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="fake cache with known error rates (self-test)")
    ap.add_argument("--classifiers", default=None, help="override the tier's classifier list, e.g. svm_rbf,rf")
    ap.add_argument("--jmin_only", action="store_true", help="run only the post-hoc M2 variants with the TPR-FPR rule (separate folder)")
    ap.add_argument("--suffix", default="v2", help="results sub-folder suffix; v2 = corrected attribution metrics (P5 revision), v3 = v2 + 95% CIs")
    ap.add_argument("--timings", default=None, help="run only these timings, e.g. in_control,imaging_only,product_only")
    args = ap.parse_args()
    cfg = load_config(args.config, quick=args.quick or None)
    mc = cfg["monitor"]
    res_dir = ensure_dir(cfg["paths"]["results"])
    out_dir = ensure_dir(Path(res_dir) / ((f"grid_{args.tier}" if not args.synthetic else "grid_synthetic") + ("_jmin" if args.jmin_only else "")
                                          + (f"_{args.suffix}" if args.suffix else "")))
    prev = load_grid(out_dir)
    done = set(zip(prev["scenario"], prev["classifier"])) if len(prev) else set()

    if args.synthetic:
        classifiers, products, imaging = ["synthetic"], ["none", "step10"], ["shifted"]
    else:
        from src.data.domains import all_domains

        drift_domains = [d for d in all_domains(cfg) if d not in ("calib", "pool")]
        classifiers, products, imaging = resolve_tier(cfg, args.tier, drift_domains)
        best = Path(res_dir) / "best_classical.txt"
        classifiers = [best.read_text().strip() if c == "best_classical" else c for c in classifiers]
        if args.classifiers:
            classifiers = args.classifiers.split(",")
    scenarios = valid_scenarios(products, ["none"] + imaging, cfg["grid"]["timing"])
    if args.timings:
        keep = set(args.timings.split(","))
        scenarios = [s for s in scenarios if s.timing in keep]
    log(f"tier {args.tier}: {len(scenarios)} scenarios x {len(classifiers)} classifiers, {mc['replicates']} streams each")

    pools_by_clf, cal_by_clf = {}, {}
    for clf in classifiers:
        pools = synthetic_pools() if args.synthetic else load_pools(cfg, clf, ["calib", "pool"] + imaging)
        pools_by_clf[clf] = pools
        t0 = time.time()
        cal = calibrate(pools["calib"], mc, seed=cfg["seed"])
        cal_by_clf[clf] = cal
        save_json({"tpr": cal.tpr, "fpr": cal.fpr, "achieved_arl0": {f"{m}|{k}": v for (m, k), v in cal.achieved.items()},
                   "input_thresholds": {f"{a}|{b}": v for (a, b), v in cal.input_g.items()}}, Path(res_dir) / f"calibration_{clf}.json")
        log(f"calibrated {clf}: TPR {cal.tpr:.3f} FPR {cal.fpr:.3f}, achieved ARL0 " + ", ".join(f"{m}/{k}={v:.0f}" for (m, k), v in cal.achieved.items()) + f" ({time.time() - t0:.0f}s)")

    W, n, T, R = mc["window_batches"], mc["batch_size_n"], mc["n_batches"], mc["replicates"]
    # labelled-only baseline: m hand-labelled tubers per batch, no classifier (same ARL0 as every other monitor)
    label_m = mc.get("label_only_m", [2, 5, 10])
    label_charts = {} if args.jmin_only else {
        m: calibrate_label_chart(m, mc["p0"], "ewma", mc["ewma_lambda"], mc["arl0"], mc["calib_replicates"], mc["calib_length"], cfg["seed"])[0]
        for m in label_m}
    variants = m2_variants(50 if 50 in mc["spot_check_k"] else mc["spot_check_k"][0], mc["spot_check_k"])
    if args.jmin_only:
        variants = [M2Config(kind="ewma", k=k, jmin=0.5) for k in mc["spot_check_k"]] + [M2Config(kind="shewhart", k=50, jmin=0.5)]
    ref_pools = pools_by_clf[classifiers[0]]
    for sc in scenarios:
        todo = [c for c in classifiers if (sc.key, c) not in done]
        if not todo:
            continue
        t0 = time.time()
        seed = scenario_seed(sc.key, cfg["seed"])
        clean = ref_pools["pool"]
        drift = ref_pools[sc.imaging] if sc.imaging != "none" else None
        st = sample_streams(sc, clean, drift, R, T, n, mc["p0"], mc["tau_range"], mc["gap_imaging_then_product"], seed)
        phi = batch_phi_sums(st, clean, drift)                     # shared by all classifiers (common random numbers)
        ptrue = st.y.mean(2)
        rows = []
        for clf in todo:
            pools, cal = pools_by_clf[clf], cal_by_clf[clf]
            c_pool, d_pool = pools["pool"], (pools[sc.imaging] if sc.imaging != "none" else None)
            pred = gather(st, c_pool, d_pool, "pred")
            phat = pred.mean(2)
            ks_feats = None
            for mon in (() if args.jmin_only else ("M0", "M1", "Oracle")):
                for kind in cfg["grid"]["charts"]:
                    alarms, est = run_simple(mon, kind, cal, phat, ptrue)
                    causes = np.where(alarms, PRODUCT, 0).astype(np.int8)
                    rows.append({"monitor": mon, "chart": kind, **evaluate(causes, est, st, mc["max_delay"], attribute=False)})
            for m, ch in label_charts.items():
                alarms, est = run_label_only(ch, st.y, m)
                causes = np.where(alarms, PRODUCT, 0).astype(np.int8)
                rows.append({"monitor": f"LabelOnly[m={m}]", "chart": "ewma", "labels_per100": 100 * m,
                             **evaluate(causes, est, st, mc["max_delay"], attribute=False)})
            for v in variants:
                if v.test == "ks" and ks_feats is None:
                    ks_feats = conf_hist(gather(st, c_pool, d_pool, "conf")).sum(2)
                feats = phi if v.test == "mmd" else ks_feats
                info = {}
                causes, est, inc = run_m2(v, cal, st, (c_pool, d_pool), feats, pred, W, seed, info=info)
                img_on = np.arange(T)[None, :] >= st.tau_i[:, None]
                susp = info["suspended"]
                r = {"monitor": v.name, "chart": v.kind, "inconclusive_spotchecks": inc,
                     "spotchecks": info["n_spotchecks"], "labels_per100": 100 * v.k * info["n_spotchecks"] / (R * T),
                     "suspended_pct": 100 * float(susp.mean()),
                     "suspended_pct_after_imaging": 100 * float(susp[img_on].mean()) if img_on.any() else 0.0,
                     **evaluate(causes, est, st, mc["max_delay"], attribute=True)}
                rows.append(r)
            for r in rows:
                if "classifier" not in r:
                    r.update({"scenario": sc.key, "timing": sc.timing, "product": sc.product, "imaging": sc.imaging, "classifier": clf, "replicates": R})
            ex = Path(res_dir) / f"example_stream_{sc.imaging}.npz"
            if sc.timing == "imaging_then_product" and sc.product == "step10" and clf == classifiers[0] and not args.jmin_only and not ex.exists():
                save_example(ex, sc, st, cal, phat, ptrue, phi, pred, (c_pool, d_pool), W, seed)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"{zlib.crc32((sc.key + '|' + ','.join(todo)).encode()):08x}.csv", index=False)
        log(f"{sc.key}: {len(todo)} classifier(s) done in {time.time() - t0:.1f}s")
    load_grid(out_dir).to_csv(Path(res_dir) / f"{out_dir.name}.csv", index=False)
    log(f"grid -> {Path(res_dir) / (out_dir.name + '.csv')}")


def load_grid(out_dir) -> pd.DataFrame:
    """All finished cells of one tier (one CSV per cell, so columns may differ between cells)."""
    parts = sorted(Path(out_dir).glob("*.csv"))
    return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()


def save_example(path, sc, st, cal, phat, ptrue, phi, pred, pools, W, seed):
    """One stream (replicate 0) with all three monitors, for figure F3."""
    from src.layer2.monitors import Chart

    r = slice(0, 1)
    sub = type(st)(st.idx[r], st.y[r], st.dom[r], st.p_true[r], st.tau_p[r], st.tau_i[r])
    a0, e0 = run_simple("M0", "ewma", cal, phat[r], ptrue[r])
    a1, e1 = run_simple("M1", "ewma", cal, phat[r], ptrue[r])
    c2, e2, _ = run_m2(M2Config(kind="ewma", k=50), cal, sub, pools, phi[r], pred[r], W, seed)
    info = {}
    c2j, e2j, _ = run_m2(M2Config(kind="ewma", k=100, jmin=0.5), cal, sub, pools, phi[r], pred[r], W, seed, info=info)
    np.savez(path, scenario=sc.key, cause_m2j=c2j[0], est_m2j=e2j[0], suspended_m2j=info["suspended"][0], ptrue=ptrue[0], p_true=st.p_true[0], est_m0=e0[0], est_m1=e1[0], est_m2=e2[0],
             alarm_m0=a0[0], alarm_m1=a1[0], cause_m2=c2[0], tau_p=st.tau_p[0], tau_i=st.tau_i[0],
             limit_m0=cal.charts[("M0", "ewma")].width, centre_m0=cal.charts[("M0", "ewma")].c,
             limit_m1=cal.charts[("M1", "ewma")].width, centre_m1=cal.charts[("M1", "ewma")].c, lam=cal.charts[("M0", "ewma")].lam)


if __name__ == "__main__":
    main()
