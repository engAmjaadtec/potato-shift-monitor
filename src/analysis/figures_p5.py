"""Figures of the P5 paper (Fig. 1 robustness, Fig. 3 example streams, main trade-off figure).

Every number is read from a results file, none is typed in:
  Fig. 1   results/layer1_shift.csv (macro-F1) and results/layer1_fpr.csv (healthy FPR; src.analysis.layer1_fpr)
  Fig. 3   results/figure_data/ex_*.txt (streams exported from results/example_stream_*.npz)
  main     results/tables/monitoring_summary.csv (src.analysis.monitoring_summary; 95% CIs as error bars)
    python -m src.analysis.figures_p5     # writes the PDFs/PNGs into results/figures/
"""
import os
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

DATA = Path(__file__).resolve().parents[2] / "results" / "figure_data"
OUT = Path(__file__).resolve().parents[2] / "results" / "figures"
os.chdir(OUT)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
COL = {"MobileNetV2": "#3F5F8A", "SVM (colour+texture)": "#94742B", "CNN (scratch)": "#3B7A75"}
CAUSE = {1: ("product", "#A34A36"), 2: ("imaging", "#3F5F8A"), 3: ("both", "#6A5489")}

# ---------------- Fig. 1: what blur and brightness do to each classifier
RES = DATA.parent
NAMES = {"mobilenetv2": "MobileNetV2", "cnn_scratch": "CNN (scratch)", "svm_rbf[color+texture]": "SVM (colour+texture)"}
l1 = pd.read_csv(RES / "layer1_shift.csv").merge(pd.read_csv(RES / "layer1_fpr.csv"), on=["classifier", "domain"])
l1 = l1[l1.classifier.isin(NAMES)].assign(classifier=lambda d: d.classifier.map(NAMES),
                                          domain=lambda d: d.domain.replace({"pool": "clean"}))
fig, ax = plt.subplots(2, 2, figsize=(3.45, 3.1), sharex=True)
for j, (cor, name) in enumerate([("gaussian_blur", "Gaussian blur"), ("brightness", "Brightness")]):
    for clf, c in COL.items():
        s = l1[l1.classifier == clf].set_index("domain")
        doms = ["clean"] + [f"{cor}-{k}" for k in (1, 2, 3)]
        ax[0, j].plot(range(4), s.loc[doms, "macro_f1"], "-o", color=c, ms=3, lw=1.3, label=clf)
        ax[1, j].plot(range(4), s.loc[doms, "fpr"], "-o", color=c, ms=3, lw=1.3)
    ax[0, j].set_title(name)
    ax[1, j].set_xticks(range(4), ["0", "1", "2", "3"])
    ax[1, j].set_xlabel("severity (0 = clean)")
    for i in range(2):
        ax[i, j].set_ylim(-0.03, 1.0)
        ax[i, j].grid(axis="y", lw=0.4, alpha=0.5)
ax[0, 0].set_ylabel("macro-F1")
ax[1, 0].set_ylabel("healthy FPR")
for a in ax[:, 1]:
    a.set_yticklabels([])
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01), handlelength=1.4, columnspacing=0.8)
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.4)
fig.savefig("F1_blur_brightness.pdf"); fig.savefig("F1_blur_brightness.png", dpi=220); plt.close(fig)


# ---------------- Fig. 3: one failure (brightness) and one success (blur)
def load(f):
    d = {}
    for line in open(f).read().splitlines():
        k, _, v = line.partition(" ")
        d[k] = v
    hdr = d["tau_i"].split()
    tau_i, tau_p = int(hdr[0]), int(hdr[2])
    dec = lambda s: np.array([ord(ch) - 48 for ch in s]) / 50
    causes = lambda s: [(int(a), int(b)) for a, b in (x.split(":") for x in s.split())] if s.strip() else []
    sus = d.get("susp", "").strip()
    if "-" in sus:
        a, b = map(int, sus.split("-")); sus = list(range(a, b + 1))
    else:
        sus = [int(x) for x in sus.split()] if sus else []
    return dict(tau_i=tau_i, tau_p=tau_p, ptrue=dec(d["ptrue"]), m0=dec(d["m0"]), a0=[int(x) for x in d["a0"].split()],
                c2=causes(d["c2"]), c2j=causes(d["c2j"]), sus=sus)


ex = [("(a) Brightness: M2 adds false alarms", load(DATA / "ex_bright.txt")),
      ("(b) Blur: M0 alarms every batch, the rule pauses", load(DATA / "ex_blur.txt"))]
fig, axes = plt.subplots(2, 2, figsize=(7.1, 2.9), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
for j, (title, e) in enumerate(ex):
    a, r = axes[0, j], axes[1, j]
    t = np.arange(300)
    a.plot(t, e["ptrue"] * 100, color="#8A949E", lw=0.8, label="true defect rate")
    a.plot(t, e["m0"] * 100, color="#1B2A3A", lw=0.8, alpha=0.85, label="predicted (M0)")
    a.set_ylim(0, 100 if e["m0"].max() > 0.5 else 40)
    a.set_ylabel("defects in batch (%)")
    a.set_title(title, loc="left")
    for ax_ in (a, r):
        ax_.axvline(e["tau_i"], color="#3F5F8A", ls="--", lw=0.9)
        ax_.axvline(e["tau_p"], color="#A34A36", ls="--", lw=0.9)
    ty = a.get_ylim()[1] * (0.6 if a.get_ylim()[1] > 50 else 0.97)
    a.text(e["tau_i"] + 2, ty, "image\nchange", color="#3F5F8A", fontsize=6.5, va="top")
    a.text(e["tau_p"] + 2, ty, "+10 pp\ndefects", color="#A34A36", fontsize=6.5, va="top")
    rows = [("M0", [(x, 1) for x in e["a0"]]), ("M2", e["c2"]), ("M2 + rule", e["c2j"])]
    for i, (name, ev) in enumerate(rows):
        y = 2 - i
        for x, cz in ev:
            r.plot([x, x], [y - 0.32, y + 0.32], color=CAUSE[cz][1], lw=1.1)
    if e["sus"]:
        r.axvspan(min(e["sus"]), max(e["sus"]) + 1, ymin=0.02, ymax=0.3, color="#94742B", alpha=0.18, lw=0)
        r.text(min(e["sus"]) + 3, -0.55, "product monitoring paused", fontsize=6.5, color="#7A5F22", va="center")
    r.set_yticks([2, 1, 0], [n for n, _ in rows])
    r.set_ylim(-0.9, 2.6)
    r.set_xlabel("batch (50 tubers each)")
    r.spines["left"].set_visible(False)
    r.tick_params(axis="y", length=0)
handles = [Line2D([], [], color="#8A949E", lw=1.2, label="true defect rate"), Line2D([], [], color="#1B2A3A", lw=1.2, label="predicted rate (M0)")]
handles += [Line2D([], [], color=c, lw=1.5, label=f"alarm: {n}") for n, c in CAUSE.values()]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.3)
fig.savefig("F3_example_streams.pdf"); fig.savefig("F3_example_streams.png", dpi=220); plt.close(fig)

# ---------------- Main figure: false alarms, missed defects and delay
mons = ["M0 naive", "M2 planned", "M2 + camera rule", "Labels only\n(10 per batch)", "Oracle\n(not usable)"]
cols = ["#5B6672", "#3B7A75", "#94742B", "#5A5590", "#C9CED3"]
summ = pd.read_csv(RES / "tables" / "monitoring_summary.csv")
KEYS = ["M0", "M2", "M2+rule", "Labels10", "Oracle"]


def series(metric, scenario):
    d = summ[(summ.metric == metric) & (summ.scenario == scenario)].set_index("monitor").loc[KEYS]
    return d.value.to_numpy(), np.vstack([d.value - d.ci_low, d.ci_high - d.value]).clip(0)


fa, fa_err = series("false_alarms_per100", "harmful_mean")             # harmful image change, mean of 3 shifts
miss_tog, tog_err = series("missed_pct_harmful", "together")           # rise starts with the image change
miss_first, first_err = series("missed_pct_harmful", "image_first")    # image changes 50 batches before the rise
delay, delay_err = series("delay_batches", "step10")                   # +10 pp step, healthy camera
pct = lambda v: "0" if v == 0 else "<0.1" if v < 0.1 else f"{v:.1f}" if v < 1 else f"{v:.0f}"
EB = {"ecolor": "#2B261F", "elinewidth": 0.7, "capsize": 1.5}
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.25), gridspec_kw={"width_ratios": [1.05, 1.15, 0.9]})
y = np.arange(len(mons))[::-1]
ax[0].barh(y, fa, color=cols, height=0.62, xerr=fa_err, error_kw=EB)
ax[0].set_xscale("symlog", linthresh=1)
ax[0].set_xlim(0, 150)
ax[0].set_xticks([0, 1, 10, 100], ["0", "1", "10", "100"])
for yi, v in zip(y, fa):
    ax[0].text(v * 1.35 + 0.08, yi, f"{v:.2f}" if v < 10 else f"{v:.0f}", va="center", fontsize=7)
ax[0].set_title("(a) False alarms / 100 batches\nharmful image change", loc="left")
ax[0].set_yticks(y, mons)
w = 0.34
ax[1].barh(y + w / 2, miss_tog, height=w, color=cols, xerr=tog_err, error_kw=EB, label="rise starts with the image change")
ax[1].barh(y - w / 2, miss_first, height=w, color=cols, alpha=0.55, hatch="////", edgecolor="white", lw=0, xerr=first_err, error_kw=EB, label="image changes first")
for yi, a_, b_ in zip(y, miss_tog, miss_first):
    ax[1].text(a_ + 7, yi + w / 2, pct(a_), va="center", fontsize=6.5)
    ax[1].text(b_ + 7, yi - w / 2, pct(b_), va="center", fontsize=6.5)
ax[1].set_xlim(0, 115)
ax[1].set_title("(b) Defect rises missed (%)\nsolid: together; hatched: image first", loc="left", fontsize=8)
ax[1].set_yticks(y, [""] * len(y))
ax[2].barh(y, delay, color=cols, height=0.62, xerr=delay_err, error_kw=EB)
for yi, v in zip(y, delay):
    ax[2].text(v + 0.9, yi, f"{v:.1f}", va="center", fontsize=7)
ax[2].set_xlim(0, 8)
ax[2].set_title("(c) Delay, +10 pp rise\nhealthy camera (batches)", loc="left")
ax[2].set_yticks(y, [""] * len(y))
for a in ax:
    a.grid(axis="x", lw=0.4, alpha=0.5)
fig.tight_layout(w_pad=0.6)
fig.savefig("F_main_tradeoff.pdf"); fig.savefig("F_main_tradeoff.png", dpi=220); plt.close(fig)
print("ok")
