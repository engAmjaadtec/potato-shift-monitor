"""Build every table (LaTeX) and figure (PDF/PNG) of the paper from results/*.csv. No number is typed by hand.

    python -m src.analysis.make_tables            # writes results/tables/*.tex and results/figures/*
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import ensure_dir, load_config, log

NICE = {"logreg": "Logistic regression", "svm_rbf": "SVM (RBF)", "rf": "Random forest", "knn": "k-NN", "majority": "Majority class",
        "cnn_scratch": "CNN from scratch", "mobilenetv2": "MobileNetV2 fine-tuned", "mobilenetv2_noaug": "MobileNetV2, no augmentation",
        "mnv2_emb_svm": "MobileNetV2 emb. + SVM"}
DOM = {"pool": "clean", "brightness-3": "bright-3", "gaussian_blur-3": "blur-3", "natural_background": "background", "natural_device": "device"}


def pm(mean, sd=None, d=3):
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "--"
    return f"{mean:.{d}f}" if sd is None or np.isnan(sd) else f"{mean:.{d}f} $\\pm$ {sd:.{d}f}"


def latex_table(df: pd.DataFrame, caption: str, label: str, note: str = "", colfmt: str | None = None) -> str:
    colfmt = colfmt or "l" + "c" * (df.shape[1] - 1)
    lines = ["\\begin{table*}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{{colfmt}}}", "\\toprule",
             " & ".join(df.columns) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(v) for v in r.values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if note:
        lines.append(f"\\\\[2pt]\\footnotesize {note}")
    lines.append("\\end{table*}")
    return "\n".join(lines)


# ------------------------------------------------------------------ Layer 1
def table_layer1(res: Path, out: Path):
    rows = []
    cl = res / "layer1_classical.csv"
    if cl.exists():
        c = pd.read_csv(cl)
        c = c[~c["model"].str.contains(r"\[")]
        for _, r in c.iterrows():
            rows.append({"Model": NICE.get(r["model"], r["model"]), "CV macro-F1": pm(r["cv_macro_f1_mean"], r["cv_macro_f1_std"]),
                         "Test macro-F1": pm(r.get("pool:macro_f1")), "Defect recall": pm(r.get("pool:defect_recall")), "ECE": pm(r.get("pool:ece")),
                         **{f"F1 {v}": pm(r.get(f"{k}:macro_f1")) for k, v in DOM.items() if k != "pool"},
                         "CPU ms": pm(r.get("cpu_ms_per_tuber"), d=1)})
    dp = res / "layer1_deep.csv"
    if dp.exists():
        d = pd.read_csv(dp)
        for m, g in d.groupby("model", sort=False):
            def ms(col, dd=3):
                if col not in g or g[col].isna().all():
                    return "--"
                return pm(g[col].mean(), g[col].std(ddof=1) if len(g) > 1 else None, dd)
            rows.append({"Model": NICE.get(m, m), "CV macro-F1": ms("cv_macro_f1_mean"), "Test macro-F1": ms("pool:macro_f1"),
                         "Defect recall": ms("pool:defect_recall"), "ECE": ms("pool:ece"),
                         **{f"F1 {v}": ms(f"{k}:macro_f1") for k, v in DOM.items() if k != "pool"}, "CPU ms": ms("cpu_ms_per_tuber", 1)})
    if not rows:
        return
    t = pd.DataFrame(rows)
    note = "Classical models: mean $\\pm$ std over 5 group-aware CV folds (train+val) and one test on the held-out stream pool. Deep models: mean $\\pm$ std over seeds. Natural shifts (background, device) report binary-level metrics only where six-class labels do not apply."
    (out / "T1_layer1.tex").write_text(latex_table(t, "Layer 1 classifiers on clean and shifted images.", "tab:layer1", note))
    t.to_csv(out / "T1_layer1.csv", index=False)


def table_cost(res: Path, out: Path):
    rows = []
    if (res / "layer1_classical.csv").exists():
        c = pd.read_csv(res / "layer1_classical.csv")
        for _, r in c[~c["model"].str.contains(r"\[") & (c["model"] != "majority")].iterrows():
            rows.append({"Model": NICE.get(r["model"], r["model"]), "Size (MB)": f"{r['size_mb']:.2f}", "Train time (s)": f"{r['train_time_s']:.1f}", "CPU ms / tuber": pm(r.get("cpu_ms_per_tuber"), d=1)})
    if (res / "layer1_deep.csv").exists():
        d = pd.read_csv(res / "layer1_deep.csv")
        for m, g in d.groupby("model", sort=False):
            size = g["size_mb"].mean() if "size_mb" in g and g["size_mb"].notna().any() else np.nan
            rows.append({"Model": NICE.get(m, m), "Size (MB)": "--" if np.isnan(size) else f"{size:.2f}", "Train time (s)": f"{g['train_time_s'].mean():.0f}",
                         "CPU ms / tuber": pm(g["cpu_ms_per_tuber"].mean(), d=1) if "cpu_ms_per_tuber" in g and g["cpu_ms_per_tuber"].notna().any() else "--"})
    if rows:
        t = pd.DataFrame(rows)
        (out / "T_cost.tex").write_text(latex_table(t, "Cost of each classifier (training on a Colab T4 GPU or CPU; inference on CPU, batch size 1, including feature extraction for classical models).", "tab:cost"))


def table_ablation_features(res: Path, out: Path):
    p = res / "layer1_classical.csv"
    if not p.exists():
        return
    c = pd.read_csv(p)
    keep = c[c["model"].str.match(r"^(svm_rbf|rf)")]
    if keep.empty:
        return
    t = pd.DataFrame({"Model (feature groups)": keep["model"].str.replace("svm_rbf", "SVM").str.replace("rf", "RF").str.replace("[", " (", regex=False).str.replace("]", ")", regex=False),
                      "CV macro-F1": [pm(a, b) for a, b in zip(keep["cv_macro_f1_mean"], keep["cv_macro_f1_std"])],
                      "Test macro-F1": [pm(v) for v in keep["pool:macro_f1"]]})
    (out / "T_ablation_features.tex").write_text(latex_table(t, "Feature-group ablation (no group name = colour + texture + shape).", "tab:abl_feat"))


def table_datasheet(res: Path, out: Path):
    p = res / "datasheet_counts.csv"
    if not p.exists():
        return
    d = pd.read_csv(p).rename(columns={"class6": "Class", "train": "Train", "val": "Val", "calib": "Calib", "pool": "Pool", "total": "Total"})
    d = d.rename(columns={d.columns[0]: "Class"})
    (out / "T_datasheet.tex").write_text(latex_table(d, "PotatoCare v2 after de-duplication: images per class and split.", "tab:datasheet").replace("table*", "table"))


def fig_f2(res: Path, figs: Path):
    p = res / "layer1_shift.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    d = d[d["domain"].str.contains(r"-\d$")]
    d[["kind", "sev"]] = d["domain"].str.rsplit("-", n=1, expand=True)
    d["sev"] = d["sev"].astype(int)
    clean = pd.read_csv(p)
    clean = clean[clean["domain"] == "pool"].set_index("classifier")["macro_f1"]
    kinds = sorted(d["kind"].unique())
    fig, axes = plt.subplots(1, len(kinds), figsize=(3 * len(kinds), 2.8), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), kinds):
        for clf, g in d[d["kind"] == k].groupby("classifier"):
            g = g.sort_values("sev")
            ax.plot([0] + g["sev"].tolist(), [clean.get(clf, np.nan)] + g["macro_f1"].tolist(), marker="o", label=NICE.get(clf, clf))
        ax.set_title(k.replace("_", " "))
        ax.set_xlabel("severity")
        ax.set_xticks([0, 1, 2, 3])
    np.atleast_1d(axes)[0].set_ylabel("macro-F1 (stream pool)")
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(figs / "F2_f1_vs_severity.pdf")
    fig.savefig(figs / "F2_f1_vs_severity.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Layer 2
def load_grid(res: Path, tier: str) -> pd.DataFrame:
    parts = [res / f"grid_{tier}.csv", res / f"grid_{tier}_jmin.csv"]
    dfs = [pd.read_csv(p) for p in parts if p.exists()]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def ci(row, a="ced_batches"):
    return f"{row[a]:.1f} [{row['ced_ci_low']:.1f}, {row['ced_ci_high']:.1f}]" if pd.notna(row.get(a)) else "--"


def table_t3(g: pd.DataFrame, out: Path, clf: str, chart: str, main_m2: str, name: str):
    g = g[(g["classifier"] == clf) & (g["chart"] == chart)]
    if g.empty:
        return
    mons = ["M0", "M1", main_m2, "Oracle"]
    rows = []
    for (timing, prod, img), s in g.groupby(["timing", "product", "imaging"], sort=False):
        s = s.set_index("monitor")
        label = {"in_control": "In control", "product_only": f"Product {prod}", "imaging_only": f"Imaging: {img}",
                 "imaging_then_product": f"Imaging ({img}) then product {prod}", "simultaneous": f"Simultaneous: {img} + {prod}"}[timing]
        if timing in ("in_control", "imaging_only"):
            metric = "False alarms / 100 batches"
            vals = [f"{s.loc[m, 'false_product_per100']:.2f}" if m in s.index else "--" for m in mons]
        elif timing == "product_only":
            metric = "CED, batches [95\\% CI] $\\cdot$ missed"
            vals = [f"{ci(s.loc[m])} $\\cdot$ {s.loc[m, 'missed_rate']:.2f}" if m in s.index else "--" for m in mons]
        else:
            metric = "CED $\\cdot$ wrong-cause rate"
            vals = [f"{s.loc[m, 'ced_batches']:.1f} $\\cdot$ {s.loc[m, 'wrong_cause_rate']:.2f}" if m in s.index and pd.notna(s.loc[m, "ced_batches"]) else "--" for m in mons]
        rows.append([label, metric] + vals)
    t = pd.DataFrame(rows, columns=["Scenario", "Metric", "M0 naive", "M1 corrected", "M2 shift-aware", "Oracle"])
    t.to_csv(out / f"{name}.csv", index=False)
    note = f"All monitors calibrated by simulation to the same in-control ARL$_0$ = 200 batches ({chart.upper()}, classifier: {NICE.get(clf, clf)}). Means over the grid's replicate streams; delay in batches of 50 tubers."
    (out / f"{name}.tex").write_text(latex_table(t, "Main monitoring result.", f"tab:{name}", note, "llcccc"))


def table_t4(g: pd.DataFrame, out: Path, clf: str, main_m2: str):
    s = g[(g["classifier"] == clf) & (g["monitor"] == main_m2) & (g["chart"] == "ewma")]
    cols = [c for c in s.columns if c.startswith("conf_")]
    if s.empty or not cols:
        return
    tot = s[cols].sum()
    rows = []
    for tr in ("product", "imaging", "both"):
        rows.append([tr.capitalize()] + [int(tot.get(f"conf_{tr}_{cl}", 0)) for cl in ("product", "imaging", "both", "none")])
    t = pd.DataFrame(rows, columns=["True $\\backslash$ reported", "Product", "Imaging", "Both", "No alarm"])
    t.to_csv(out / "T4_attribution.csv", index=False)
    (out / "T4_attribution.tex").write_text(latex_table(t, "Cause attribution of M2 (counts of first alarms after each change, all scenarios pooled).", "tab:t4"))


def table_t2(g: pd.DataFrame, out: Path, clf: str, main_m2: str):
    s = g[(g["classifier"] == clf) & (g["chart"] == "ewma") & g["monitor"].isin(["M0", "M1", main_m2])]
    if s.empty:
        return
    s = s.assign(col=np.where(s["timing"] == "in_control", "No drift", np.where(s["timing"] == "product_only", "Product " + s["product"], np.where(s["timing"] == "imaging_only", s["imaging"], s["imaging"] + " + " + s["product"]))))
    p = s.pivot_table(index="monitor", columns="col", values="mae_post_pp", aggfunc="mean").round(2)
    p.index = [{"M0": "Classify \\& count (M0)", "M1": "Adjusted count (M1)"}.get(i, "M2 after spot-check") for i in p.index]
    p = p.reset_index().rename(columns={"index": "Estimator"})
    (out / "T2_prevalence_mae.tex").write_text(latex_table(p, "Batch defect-rate estimation error (MAE, percentage points) after the change point.", "tab:t2"))


def table_ablation_m2(g: pd.DataFrame, out: Path, clf: str):
    s = g[(g["classifier"] == clf) & g["monitor"].str.startswith("M2") & (g["chart"] == "ewma")]
    if s.empty:
        return
    agg = s.groupby("monitor").agg(false_alarms=("false_product_per100", "mean"), ced=("ced_batches", "mean"), wrong=("wrong_cause_rate", "mean"),
                                   attr_f1=("attribution_macro_f1", "mean"), inconclusive=("inconclusive_spotchecks", "sum")).reset_index()
    agg = agg.round(3)
    agg.columns = ["M2 variant", "False product alarms / 100", "CED (batches)", "Wrong-cause rate", "Attribution macro-F1", "Inconclusive spot-checks"]
    (out / "T_ablation_m2.tex").write_text(latex_table(agg, "Ablation of M2 (EWMA, averaged over all scenarios of the tier).", "tab:abl_m2"))
    agg.to_csv(out / "T_ablation_m2.csv", index=False)


def fig_f3(res: Path, figs: Path):
    p = res / "example_stream.npz"
    if not p.exists():
        return
    z = np.load(p, allow_pickle=True)
    T = len(z["ptrue"])
    t = np.arange(T)
    lam = float(z["lam"])

    def ewma(x):
        out, s = np.empty_like(x), x[:10].mean()
        for i, v in enumerate(x):
            s = lam * v + (1 - lam) * s
            out[i] = s
        return out

    fig, axes = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
    panels = [("(a) M0 - naive chart on predicted defects", z["est_m0"], z["alarm_m0"], None),
              ("(b) M1 - corrected chart (fixed error rates)", z["est_m1"], z["alarm_m1"], None),
              ("(c) M2 - shift-aware monitor", z["est_m2"], z["cause_m2"] > 0, z["cause_m2"])]
    for ax, (title, est, alarm, cause) in zip(axes, panels):
        ax.plot(t, ewma(est.astype(float)), lw=1.2, label="EWMA of estimate")
        ax.plot(t, z["p_true"], ":", color="k", lw=1, label="true defect rate")
        ti, tp = int(z["tau_i"]), int(z["tau_p"])
        if ti < T:
            ax.axvspan(ti, T, color="gold", alpha=0.12)
        if tp < T:
            ax.axvspan(tp, T, color="steelblue", alpha=0.10)
        for a in np.flatnonzero(alarm):
            col = {1: "crimson", 2: "darkorange", 3: "purple"}.get(int(cause[a]) if cause is not None else 1)
            ax.axvline(a, color=col, lw=0.6, alpha=0.6)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylabel("defect rate")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[-1].set_xlabel("batch (n = 50 tubers)")
    fig.text(0.01, 0.005, "One simulated stream re-sampled from real cached predictions. Shading: yellow = imaging drift, blue = product drift. Lines: red product, orange imaging, purple both.", fontsize=6)
    fig.tight_layout()
    fig.savefig(figs / "F3_example_stream.pdf")
    fig.savefig(figs / "F3_example_stream.png", dpi=200)
    plt.close(fig)


def fig_f5(g: pd.DataFrame, res: Path, figs: Path, main_m2: str):
    sh = res / "layer1_shift.csv"
    if g.empty or not sh.exists():
        return
    l1 = pd.read_csv(sh)
    fa = g[(g["timing"] == "imaging_only") & (g["chart"] == "ewma")]
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for (clf, mon), s in fa[fa["monitor"].isin(["M0", main_m2])].groupby(["classifier", "monitor"]):
        rec = l1[(l1["classifier"] == clf) & l1["domain"].isin(s["imaging"].unique())]["defect_recall"].mean()
        ax.scatter(rec, s["false_product_per100"].mean(), marker="o" if mon == "M0" else "^", s=40, label=f"{NICE.get(clf, clf)} / {'M0' if mon == 'M0' else 'M2'}")
    ax.set_xlabel("defect recall under imaging drift (Layer 1)")
    ax.set_ylabel("false product alarms / 100 batches")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(figs / "F5_classifier_vs_monitor.pdf")
    fig.savefig(figs / "F5_classifier_vs_monitor.png", dpi=200)
    plt.close(fig)


def fig_f6(g: pd.DataFrame, figs: Path, clf: str):
    s = g[(g["classifier"] == clf) & g["monitor"].str.match(r"M2\[mmd,label,k=\d+\]") & (g["chart"] == "ewma") & (g["timing"] != "in_control")]
    if s.empty:
        return
    s = s.assign(k=s["monitor"].str.extract(r"k=(\d+)").astype(int))
    a = s.groupby("k").agg(mae=("mae_post_pp", "mean"), inc=("inconclusive_spotchecks", "sum")).reset_index()
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(a["k"], a["mae"], marker="o")
    ax.set_xlabel("spot-check size k (labelled tubers)")
    ax.set_ylabel("defect-rate MAE after change (pp)")
    for _, r in a.iterrows():
        ax.annotate(f"{int(r['inc'])} inconclusive", (r["k"], r["mae"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    fig.tight_layout()
    fig.savefig(figs / "F6_spotcheck_budget.pdf")
    fig.savefig(figs / "F6_spotcheck_budget.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--tier", default="A")
    ap.add_argument("--classifier", default="mobilenetv2")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = Path(cfg["paths"]["results"])
    out, figs = ensure_dir(res / "tables"), ensure_dir(res / "figures")
    main_m2 = "M2[mmd,label,k=50]"
    table_datasheet(res, out)
    table_layer1(res, out)
    table_cost(res, out)
    table_ablation_features(res, out)
    fig_f2(res, figs)
    g = load_grid(res, args.tier)
    if not g.empty:
        table_t3(g, out, args.classifier, "ewma", main_m2, "T3_main_ewma")
        table_t3(g, out, args.classifier, "shewhart", "M2[mmd,label,k=50]", "T3_main_shewhart")
        table_t4(g, out, args.classifier, main_m2)
        table_t2(g, out, args.classifier, main_m2)
        table_ablation_m2(g, out, args.classifier)
        fig_f5(g, res, figs, main_m2)
        fig_f6(g, figs, args.classifier)
    fig_f3(res, figs)
    log(f"tables -> {out}, figures -> {figs}")


if __name__ == "__main__":
    main()
