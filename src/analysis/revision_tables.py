"""Extra results asked for in the P4 review (P5 revision), from the corrected (v2) grids.

    python -m src.analysis.revision_tables            # writes results/tables/R*.csv/.tex and prints a summary

R1 attribution: macro-F1 averaged over scenarios vs. macro-F1 of the pooled counts; how M2 labels real imaging changes.
R2 camera-health rule: missed defect rises and share of batches with product monitoring switched off.
R3 hold-out corruptions (tier D): the camera-health rule on motion blur, contrast and JPEG, which were not used to design it.
R4 labelling budget: labelled tubers per 100 batches for M2 vs. a chart that uses only hand-labelled tubers.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.make_tables import latex_table, load_grid
from src.utils import ensure_dir, load_config, log

MAIN, RULE = "M2[mmd,label,k=50]", "M2[mmd,label,k=100,J>=0.5]"
HARMFUL = ["gaussian_blur-3", "natural_background", "natural_device"]
CLASSES = ("product", "imaging", "both")


def macro_f1(conf: dict) -> float:
    f1s = []
    for c in CLASSES:
        tp = conf.get(f"conf_{c}_{c}", 0)
        fp = sum(conf.get(f"conf_{o}_{c}", 0) for o in CLASSES if o != c)
        fn = sum(conf.get(f"conf_{c}_{o}", 0) for o in CLASSES + ("none",) if o != c)
        if tp + fn > 0:
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s)) if f1s else np.nan


def r1_attribution(g, clf):
    rows = []
    for mon, name in [(MAIN, "M2 (planned)"), (RULE, "M2 + camera-health rule")]:
        s = g[(g.classifier == clf) & (g.monitor == mon) & (g.chart == "ewma")]
        if s.empty:
            continue
        cols = [c for c in s.columns if c.startswith("conf_")]
        tot = s[cols].sum().to_dict()
        img_n = sum(tot.get(f"conf_imaging_{c}", 0) for c in CLASSES + ("none",))
        share = {c: 100 * tot.get(f"conf_imaging_{c}", 0) / max(img_n, 1) for c in CLASSES + ("none",)}
        rows.append([name, round(s["attribution_macro_f1"].mean(), 3), round(macro_f1(tot), 3),
                     round(share["imaging"], 1), round(share["both"], 1), round(share["product"], 1), round(share["none"], 1)])
    return pd.DataFrame(rows, columns=["Monitor", "Macro-F1, mean over scenarios", "Macro-F1, pooled counts",
                                       "Imaging changes called imaging (%)", "called both (%)", "called product (%)", "no alarm (%)"])


def r2_rule_cost(g, clf, imaging):
    rows = []
    for img in imaging:
        for timing, lab in [("simultaneous", "together"), ("imaging_then_product", "image first")]:
            s = g[(g.classifier == clf) & (g.chart == "ewma") & (g.imaging == img) & (g.timing == timing)]
            if s.empty:
                continue
            r = s[s.monitor == RULE]
            m = s[s.monitor == MAIN]
            rows.append([img.replace("_", " "), lab,
                         f"{100 * m['missed_rate'].min():.0f}--{100 * m['missed_rate'].max():.0f}" if len(m) else "--",
                         f"{100 * r['missed_rate'].min():.0f}--{100 * r['missed_rate'].max():.0f}" if len(r) else "--",
                         round(r["suspended_pct_after_imaging"].mean(), 1) if len(r) else np.nan])
    return pd.DataFrame(rows, columns=["Imaging change", "Defect rise starts", "Missed, M2 (%)", "Missed, M2 + rule (%)",
                                       "Batches with product monitoring off after the image change (%)"])


def r3_holdout(g, clf):
    rows = []
    for img in sorted(set(g.imaging) - {"none"}):
        s = g[(g.classifier == clf) & (g.chart == "ewma") & (g.imaging == img)]
        io = s[s.timing == "imaging_only"].set_index("monitor")
        mix = s[s.timing.isin(["simultaneous", "imaging_then_product"])]
        def fa(m):
            return round(float(io.loc[m, "false_product_per100"]), 2) if m in io.index else np.nan
        miss = mix[mix.monitor == RULE]["missed_rate"]
        rows.append([img.replace("_", " "), fa("M0"), fa(MAIN), fa(RULE), fa("Oracle"),
                     round(float(io.loc[RULE, "suspended_pct_after_imaging"]), 1) if RULE in io.index else np.nan,
                     f"{100 * miss.min():.0f}--{100 * miss.max():.0f}" if len(miss) else "--"])
    return pd.DataFrame(rows, columns=["Hold-out imaging change", "M0", "M2", "M2 + rule", "Oracle",
                                       "Monitoring off (%)", "Rule: missed rises (%)"])


def r4_budget(g, clf):
    s = g[(g.chart == "ewma") & ((g.classifier == clf) | g.monitor.str.startswith("LabelOnly"))]
    s = s[s.monitor.isin([MAIN, RULE]) | s.monitor.str.startswith("LabelOnly")]
    rows = []
    for mon in [MAIN, RULE] + sorted(m for m in set(s.monitor) if m.startswith("LabelOnly")):
        x = s[s.monitor == mon]
        if x.empty:
            continue
        harm = x[(x.timing == "imaging_only") & x.imaging.isin(HARMFUL)]
        step = x[(x.timing == "product_only") & (x["product"] == "step10")]
        name = {MAIN: "M2 (k = 50)", RULE: "M2 + rule (k = 100)"}.get(mon, mon.replace("LabelOnly[m=", "Labels only, m = ").replace("]", " per batch"))
        rows.append([name, round(x["labels_per100"].mean(), 0), round(harm["false_product_per100"].mean(), 2),
                     round(step["ced_batches"].mean(), 1), round(100 * step["missed_rate"].mean(), 1)])
    return pd.DataFrame(rows, columns=["Monitor", "Labelled tubers / 100 batches", "False alarms / 100 (harmful imaging)",
                                       "Delay, +10 pp step (batches)", "Missed, +10 pp step (%)"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--classifier", default="mobilenetv2")
    ap.add_argument("--suffix", default="v2")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = Path(cfg["paths"]["results"])
    out = ensure_dir(res / "tables")
    gB, gD = load_grid(res, "B", args.suffix), load_grid(res, "D", args.suffix)
    tabs = {}
    if not gB.empty:
        tabs["R1_attribution"] = (r1_attribution(gB, args.classifier), "Cause attribution of M2: two ways to average, and how real imaging changes were labelled (Tier B, EWMA).")
        tabs["R2_rule_cost"] = (r2_rule_cost(gB, args.classifier, HARMFUL), "Cost of the camera-health rule under harmful imaging change (Tier B, EWMA; ranges over the product-drift levels).")
        tabs["R4_label_budget"] = (r4_budget(gB, args.classifier), "Labelling budget: M2 against a chart that uses only hand-labelled tubers (Tier B, EWMA).")
    if not gD.empty:
        tabs["R3_holdout"] = (r3_holdout(gD, args.classifier), "Camera-health rule on imaging changes not used to design it (Tier D, EWMA): false product alarms per 100 batches.")
    for name, (t, cap) in tabs.items():
        t.to_csv(out / f"{name}.csv", index=False)
        (out / f"{name}.tex").write_text(latex_table(t, cap, f"tab:{name}"))
        print(f"\n== {name}\n{t.to_string(index=False)}")
    log(f"revision tables -> {out}")


if __name__ == "__main__":
    main()
