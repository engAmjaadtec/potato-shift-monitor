"""Numbers of the main monitoring table and figure, with 95% confidence intervals, from the grid runs.

    python -m src.analysis.monitoring_summary --suffix v3

Reads results/grid_B_<suffix>.csv and results/grid_B_jmin_<suffix>.csv (MobileNetV2, EWMA) and writes
  results/tables/monitoring_summary.csv   one row per (monitor, metric, scenario): value, ci_low, ci_high
  results/tables/T_main_ci.tex            body of the paper's main table (false alarms and delays with 95% CIs)
CIs: false alarms = resampling of whole streams (500 per scenario); delay = bootstrap over detected rises;
missed rises = Wilson interval on the pooled count. A mean over several scenarios combines their CIs as
independent normal errors.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.layer2.metrics import wilson_ci

ROOT = Path(__file__).resolve().parents[2]
MONITORS = [("M0", "M0"), ("M2", "M2[mmd,label,k=50]"), ("M2+rule", "M2[mmd,label,k=100,J>=0.5]"),
            ("Labels10", "LabelOnly[m=10]"), ("Oracle", "Oracle")]
HARMFUL = ["gaussian_blur-3", "natural_background", "natural_device"]
FA_ROWS = [("in_control", "none", "No drift"), ("imaging_only", "brightness-3", "Brightness-3"),
           ("imaging_only", "gaussian_blur-3", "Gaussian blur-3"), ("imaging_only", "natural_background", "Cross-dataset: background"),
           ("imaging_only", "natural_device", "Cross-dataset: phone")]
DELAY_ROWS = [("step5", "$+5$ points"), ("step10", "$+10$ points"), ("step20", "$+20$ points"), ("ramp10", "ramp to $+10$")]
PRODUCTS = ["step5", "step10", "step20", "ramp10"]


def load(res: Path, suffix: str) -> pd.DataFrame:
    g = pd.concat([pd.read_csv(res / f"grid_B_{suffix}.csv"), pd.read_csv(res / f"grid_B_jmin_{suffix}.csv")], ignore_index=True)
    return g[(g.chart == "ewma") & ((g.classifier == "mobilenetv2"))]


def pick(g, mon, timing, product, imaging):
    r = g[(g.monitor == mon) & (g.timing == timing) & (g["product"] == product) & (g.imaging == imaging)]
    assert len(r) == 1, (mon, timing, product, imaging, len(r))
    return r.iloc[0]


def mean_ci(vals, los, his):
    """Mean of independent estimates; CI from their half-widths (normal approximation)."""
    se = np.sqrt(np.sum(((np.array(his) - np.array(los)) / 3.92) ** 2)) / len(vals)
    m = float(np.mean(vals))
    return m, max(0.0, m - 1.96 * se), m + 1.96 * se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="v3")
    ap.add_argument("--from_summary", action="store_true", help="only rebuild T_main_ci.tex from the committed summary CSV")
    args = ap.parse_args()
    res = ROOT / "results"
    if args.from_summary:
        write_tex(pd.read_csv(res / "tables" / "monitoring_summary.csv"), res)
        return
    g = load(res, args.suffix)
    rows = []
    for short, mon in MONITORS:
        for timing, imaging, _ in FA_ROWS:
            r = pick(g, mon, timing, "none", imaging)
            rows.append((short, "false_alarms_per100", imaging, r.false_product_per100, r.false_product_ci_low, r.false_product_ci_high))
        hs = [pick(g, mon, "imaging_only", "none", i) for i in HARMFUL]
        rows.append((short, "false_alarms_per100", "harmful_mean",
                     *mean_ci([r.false_product_per100 for r in hs], [r.false_product_ci_low for r in hs], [r.false_product_ci_high for r in hs])))
        for p in PRODUCTS:
            r = pick(g, mon, "product_only", p, "none")
            rows.append((short, "delay_batches", p, r.ced_batches, r.ced_ci_low, r.ced_ci_high))
            rows.append((short, "missed_pct_healthy_camera", p, 100 * r.missed_rate, 100 * r.missed_ci_low, 100 * r.missed_ci_high))
        for timing, name in (("simultaneous", "together"), ("imaging_then_product", "image_first")):
            k = n = 0
            for i in HARMFUL:
                for p in PRODUCTS:
                    r = pick(g, mon, timing, p, i)
                    k += int(round(r.missed_rate * r.n_product_events))
                    n += int(r.n_product_events)
            lo, hi = wilson_ci(k, n)
            rows.append((short, "missed_pct_harmful", name, 100 * k / n, 100 * lo, 100 * hi))
    out = pd.DataFrame(rows, columns=["monitor", "metric", "scenario", "value", "ci_low", "ci_high"]).round(3)
    (res / "tables").mkdir(exist_ok=True)
    out.to_csv(res / "tables" / "monitoring_summary.csv", index=False)
    write_tex(out, res)
    print(out.to_string())


def write_tex(out: pd.DataFrame, res: Path):
    def cell(short, metric, scen, nd):
        r = out[(out.monitor == short) & (out.metric == metric) & (out.scenario == scen)].iloc[0]
        f = f"{{:.{nd}f}}"
        return f"{f.format(r.value)} \\scriptsize[{f.format(r.ci_low)}, {f.format(r.ci_high)}]"

    lines = []
    for k, (timing, imaging, label) in enumerate(FA_ROWS):
        head = "False product alarms" if k == 0 else "per 100 batches" if k == 1 else ""
        lines.append(f"{head} & {label} & " + " & ".join(cell(s, "false_alarms_per100", imaging, 2) for s, _ in MONITORS) + r" \\")
    lines.append(r"\midrule")
    for k, (p, label) in enumerate(DELAY_ROWS):
        head = "Delay (batches)," if k == 0 else "healthy camera" if k == 1 else ""
        lines.append(f"{head} & {label} & " + " & ".join(cell(s, "delay_batches", p, 1) for s, _ in MONITORS) + r" \\")
    (res / "tables" / "T_main_ci.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
