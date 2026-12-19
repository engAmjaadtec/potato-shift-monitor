"""Build the GitHub Pages site (docs/index.html) from results/: problem, method, key results, links.

    python -m src.analysis.make_site --repo https://github.com/<team>/potato-shift-monitor --slides <url> --video <url>
"""
from __future__ import annotations

import argparse
import html
import shutil
from pathlib import Path

import pandas as pd

from src.utils import REPO_ROOT, ensure_dir, load_config

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:900px;margin:40px auto;padding:0 20px;color:#1c1c1c;line-height:1.55}
h1{font-size:1.9rem;margin-bottom:.2rem}h2{margin-top:2.2rem;border-bottom:1px solid #ddd;padding-bottom:.3rem}
.sub{color:#555}.links a{display:inline-block;margin:.6rem .8rem 0 0;padding:.45rem .9rem;border:1px solid #2b5d34;border-radius:6px;color:#2b5d34;text-decoration:none}
table{border-collapse:collapse;font-size:.85rem;margin:1rem 0;width:100%}th,td{border-bottom:1px solid #e3e3e3;padding:.35rem .5rem;text-align:left}
img{max-width:100%;border:1px solid #eee;margin:.6rem 0}.box{background:#f5f8f4;border-left:4px solid #2b5d34;padding:.7rem 1rem}
"""


P5_FIGURES = ["F1_architecture.png", "F1_blur_brightness.png", "F3_example_streams.png", "F_main_tradeoff.png"]


def table_html(csv: Path, max_rows: int = 20) -> str:
    if not csv.exists():
        return "<p><em>Not generated yet.</em></p>"
    d = pd.read_csv(csv).head(max_rows)
    d = d.replace({r"\$\\pm\$": "±", r"\$\\cdot\$": "·", r"\\%": "%"}, regex=True)
    return d.to_html(index=False, escape=True, border=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--repo", default="#")
    ap.add_argument("--paper", default="paper.pdf")
    ap.add_argument("--slides", default="")
    ap.add_argument("--video", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = Path(cfg["paths"]["results"])
    docs = ensure_dir(REPO_ROOT / "docs")
    figs = ensure_dir(docs / "figures")
    for f in figs.glob("*.png"):  # keep only the figures used in the current paper
        f.unlink()
    for name in P5_FIGURES:
        if (res / "figures" / name).exists():
            shutil.copy(res / "figures" / name, figs / name)
    imgs = {p.stem: f"figures/{p.name}" for p in figs.glob("*.png")}

    def img(prefix, cap):
        k = next((k for k in imgs if k.startswith(prefix)), None)
        return f'<figure><img src="{imgs[k]}" alt="{html.escape(cap)}"><figcaption>{html.escape(cap)}</figcaption></figure>' if k else ""

    links = [f'<a href="{args.paper}">Paper (PDF)</a>', f'<a href="{args.repo}">Code (GitHub)</a>']
    if args.slides:
        links.append(f'<a href="{args.slides}">Slides</a>')
    if args.video:
        links.append(f'<a href="{args.video}">Video demo</a>')
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>When the Camera Drifts, Not the Potatoes</title><style>{CSS}</style></head><body>
<h1>When the Camera Drifts, Not the Potatoes</h1>
<p class="sub">Shift-aware quality-drift monitoring for vision-based tuber inspection · Amjaad Afana &amp; Sarah Alzahrani · MEAI 502, Effat University</p>
<div class="links">{''.join(links)}</div>
<h2>Problem</h2>
<p>A defect-rate chart on a potato line watches a classifier, not the potatoes. When lighting, blur, background or the camera change,
the classifier's error rates move and the chart raises false alarms or hides real ones. We ask whether a monitor can tell a real
quality drift (label shift) from a camera drift (covariate shift) and say which one occurred.</p>
<div class="box"><b>Main lesson.</b> A change in the images can give false alarms about the potatoes. Pausing the monitor when the
camera looks unreliable removes these alarms but misses most real defect rises. A small hand-labelled sample per batch avoids both
errors but is two to three times slower, so we recommend it as a safety net next to the classifier chart.</div>
<h2>Method</h2>
<p><b>Layer 1</b> classifies each tuber (classical models on colour/texture/shape features, a CNN from scratch, fine-tuned MobileNetV2).
<b>Layer 2</b> monitors batches of 50 tubers: M0 charts the predicted defect rate, M1 corrects it for fixed error rates,
and M2 adds a label-aware embedding drift test, a small labelled spot-check and a rule that reports the cause of each alarm.
An exploratory camera-health rule pauses product alarms when a spot-check shows TPR &minus; FPR &lt; 0.5, and a labels-only chart
uses m hand-labelled tubers per batch and no classifier.
All monitors are calibrated to the same in-control average run length (ARL<sub>0</sub> = 200 batches) and evaluated on drift streams
re-sampled from real PotatoCare and multi-view tuber images (cross-dataset shift: background and phone).</p>
{img('F1_architecture', 'Layered architecture of the system.')}
<h2>Key results</h2>
<div class="box">Numbers below are the same as in the paper. False alarms per 100 batches; delays in batches of 50 tubers; † exploratory rule.</div>
{img('F_main_tradeoff', 'Main trade-off: false alarms, missed defect rises and delay for each monitor. The oracle is not usable in a factory.')}
<h3>1. False alarms (EWMA, MobileNetV2)</h3>{table_html(res / 'tables' / 'T3_main_ewma.csv')}
<h3>2. Missed defects: cost of the camera-health rule</h3>{table_html(res / 'tables' / 'R2_rule_cost.csv')}
<h3>3. Delay and labelling cost</h3>{table_html(res / 'tables' / 'R4_label_budget.csv')}
{img('F3_example_streams', 'Two streams: brightness (M2 adds false alarms) and blur (the rule pauses product monitoring).')}
<h3>Cause attribution (M2)</h3>{table_html(res / 'tables' / 'R1_attribution.csv')}
<h3>Camera-health rule on changes not used to design it</h3>{table_html(res / 'tables' / 'R3_holdout.csv')}
<h3>Layer 1 classifiers</h3>{table_html(res / 'tables' / 'T1_layer1.csv')}
{img('F1_blur_brightness', 'Macro-F1 and healthy FPR against blur and brightness severity.')}
<h2>Reproduce</h2>
<p>Open <code>notebooks/colab_runner.ipynb</code> on a Colab T4 GPU, or run the steps in the README. All settings are in <code>configs/config.yaml</code>.</p>
</body></html>"""
    (docs / "index.html").write_text(page)
    print("site ->", docs / "index.html")


if __name__ == "__main__":
    main()
