"""Figure F4: detection delay vs false alarms, tracing each monitor's limit from tight to loose.

x = false product alarms per 100 batches under an imaging-only drift, y = CED under a product-only drift.

    python -m src.layer2.tradeoff --classifier mobilenetv2 --imaging brightness-3 --product step10
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.layer2.metrics import evaluate
from src.layer2.monitors import PRODUCT, M2Config, calibrate, run_m2, run_simple
from src.layer2.pools import load_pools, synthetic_pools
from src.layer2.simulator import Scenario, batch_phi_sums, gather, sample_streams
from src.utils import ensure_dir, load_config, log

SCALES = [0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5, 1.8]


def scaled(cal, s):
    c = copy.deepcopy(cal)
    for key, ch in c.charts.items():
        ch.h *= s
    c.input_g = {k: g * s for k, g in c.input_g.items()}
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--classifier", default="mobilenetv2")
    ap.add_argument("--imaging", default="brightness-3")
    ap.add_argument("--product", default="step10")
    ap.add_argument("--replicates", type=int, default=200)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    mc = cfg["monitor"]
    if args.synthetic:
        pools = synthetic_pools()
        args.imaging = "shifted"
    else:
        pools = load_pools(cfg, args.classifier, ["calib", "pool", args.imaging])
    cal = calibrate(pools["calib"], mc, seed=cfg["seed"])
    R, T, n, W = args.replicates, mc["n_batches"], mc["batch_size_n"], mc["window_batches"]
    sc_img = Scenario("none", args.imaging, "imaging_only")
    sc_prod = Scenario(args.product, "none", "product_only")
    st_i = sample_streams(sc_img, pools["pool"], pools[args.imaging], R, T, n, mc["p0"], seed=11)
    st_p = sample_streams(sc_prod, pools["pool"], None, R, T, n, mc["p0"], seed=12)
    data = {}
    for name, st, drift in (("img", st_i, pools[args.imaging]), ("prod", st_p, None)):
        pred = gather(st, pools["pool"], drift, "pred")
        data[name] = (st, pred, pred.mean(2), st.y.mean(2), batch_phi_sums(st, pools["pool"], drift), drift)
    rows = []
    for s in SCALES:
        c = scaled(cal, s)
        out = {}
        for name in ("img", "prod"):
            st, pred, phat, ptrue, phi, drift = data[name]
            for mon in ("M0", "M1", "Oracle"):
                al, est = run_simple(mon, "ewma", c, phat, ptrue)
                out[(mon, name)] = evaluate(np.where(al, PRODUCT, 0).astype(np.int8), est, st, mc["max_delay"], False)
            causes, est, _ = run_m2(M2Config(k=50), c, st, (pools["pool"], drift), phi, pred, W)
            out[("M2", name)] = evaluate(causes, est, st, mc["max_delay"], True)
        for mon in ("M0", "M1", "M2", "Oracle"):
            rows.append({"monitor": mon, "scale": s, "false_alarms_per100": out[(mon, "img")]["false_product_per100"], "ced_batches": out[(mon, "prod")]["ced_batches"]})
        log(f"limit scale {s}: done")
    df = pd.DataFrame(rows)
    res = Path(ensure_dir(cfg["paths"]["results"]))
    df.to_csv(res / f"tradeoff_{args.classifier}_{args.imaging}.csv", index=False)
    figs = ensure_dir(res / "figures")
    fig, ax = plt.subplots(figsize=(4.5, 3.3))
    for mon, g in df.groupby("monitor"):
        g = g.sort_values("scale")
        ax.plot(g["false_alarms_per100"], g["ced_batches"], marker="o", ms=3, label=mon)
        cal_pt = g[g["scale"] == 1.0]
        ax.scatter(cal_pt["false_alarms_per100"], cal_pt["ced_batches"], s=40, edgecolor="k", zorder=3)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel(f"false product alarms / 100 batches ({args.imaging} only)")
    ax.set_ylabel(f"CED, batches (product {args.product})")
    ax.legend(fontsize=7)
    ax.set_title("Circles: limits calibrated to ARL$_0$ = 200", fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / f"F4_tradeoff_{args.imaging}.pdf")
    fig.savefig(figs / f"F4_tradeoff_{args.imaging}.png", dpi=200)
    log(f"F4 -> {figs}")


if __name__ == "__main__":
    main()
