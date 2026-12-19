"""Writes the slide deck files (project/deck.json, project/deck.css, project/slides/*.html)."""
import json
from pathlib import Path

ROOT = Path(__file__).parent / "project"
(ROOT / "slides").mkdir(parents=True, exist_ok=True)

ARCH = "/_blob/bcf308ff7ff5472b34dfec366e95aaed"
STREAMS = "/_blob/0fb75da8354c88235e0d57055fad9a17"

ORDER = ["cover", "waste", "line", "drift", "cost", "question", "system", "monitors",
         "layer1", "falsealarms", "missed", "delay", "streams", "recipe", "limits", "thanks"]

deck = {
    "v": 5,
    "createdOnFiles": {"v": 1, "at": "2026-12-19T16:07:44Z"},
    "lists": "css",
    "format": {"v": 1, "shared": ["project/deck.css"]},
    "title": "When the camera drifts, not the potatoes",
    "order": ORDER,
    "cover": "cover",
    "sections": {
        "s1": {"description": "The problem: a camera on the line, false alarms and wasted potatoes", "start": "cover"},
        "s2": {"description": "Our question and the system we built", "start": "question"},
        "s3": {"description": "Results: false alarms, missed defects and delay", "start": "layer1"},
        "s4": {"description": "What factories should do, and what we have not shown yet", "start": "recipe"},
    },
    "faces": {
        "space-grotesk": {"family": "Space Grotesk",
                          "href": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400..700&display=swap"},
        "inter": {"family": "Inter", "href": "https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap"},
    },
    "designSystems": [],
}

CSS = """
:root {
  --night: #17211B; --night2: #222E27; --cream: #F6F1E6; --paper: #FBF8F1; --ink: #1B2620;
  --soft: #4A574E; --softdark: #C3D0C6; --amber: #E0952F; --amberdeep: #9A5A0E;
  --blue: #6FB7D6; --bluedeep: #1F6684; --potato: #C99A5B; --flag: #D45F35; --green: #3F7D4E;
}
body { font-family: 'Inter', Arial, sans-serif; color: var(--ink); }
section { box-sizing: border-box; padding: 128px; background: var(--cream); color: var(--ink);
  display: flex; flex-direction: column; gap: 32px; }
section.dark { background: var(--night); color: var(--cream); }
section.accent { background: var(--amber); color: var(--ink); justify-content: center; }
h1, h2, h3 { font-family: 'Space Grotesk', Arial, sans-serif; margin: 0; }
h1 { font-size: 120px; line-height: 1.02; font-weight: 700; }
h2 { font-size: 72px; line-height: 1.08; font-weight: 700; }
h3 { font-size: 44px; line-height: 1.15; font-weight: 600; }
p { margin: 0; }
.eyebrow { font-size: 24px; font-weight: 700; letter-spacing: 4px; text-transform: uppercase; color: var(--amberdeep); }
.dark .eyebrow { color: var(--amber); }
.lead { font-size: 44px; line-height: 1.25; color: var(--soft); }
.dark .lead { color: var(--softdark); }
.body { font-size: 32px; line-height: 1.4; color: var(--soft); }
.dark .body { color: var(--softdark); }
.small { font-size: 24px; line-height: 1.4; color: var(--soft); }
.dark .small { color: var(--softdark); }
.accent .small { color: var(--ink); }

/* arrivals */
@keyframes rise { from { opacity: 0; transform: translateY(40px); } }
@keyframes fadein { from { opacity: 0; } }
.rise { animation: rise 700ms cubic-bezier(.2,.7,.2,1) both; animation-delay: calc(var(--i, 0) * 160ms); }
.fadein { animation: fadein 700ms ease both; animation-delay: calc(var(--i, 0) * 160ms); }

/* conveyor belt */
.belt { position: absolute; box-sizing: border-box; background: #2E3B33; border-radius: 28px; overflow: hidden;
  box-shadow: 0 24px 48px #0B120E55; }
.tread { position: absolute; left: 0; top: 124px; width: 3400px; height: 10px;
  background: repeating-linear-gradient(90deg, #4C5C52 0px, #4C5C52 40px, #2E3B33 40px, #2E3B33 80px);
  animation: tread 667ms linear infinite; }
@keyframes tread { from { transform: translateX(-80px); } to { transform: translateX(0px); } }
.potato { position: absolute; top: 22px; width: 128px; height: 92px; border-radius: 50%; background: var(--potato);
  box-shadow: inset -10px -12px 0 #A87A3F; animation: roll 14s linear infinite; }
@keyframes roll { from { transform: translateX(0px); } to { transform: translateX(1680px); } }
.spot { position: absolute; border-radius: 50%; background: #5A3A1C; }
.drift .potato { background: var(--flag); animation: roll 14s linear infinite, flag 900ms ease 1200ms both; }
@keyframes flag { from { background-color: #C99A5B; } }

/* cards */
.card { box-sizing: border-box; background: var(--paper); border-radius: 24px; padding: 48px;
  display: flex; flex-direction: column; gap: 16px; box-shadow: 0 12px 32px #1B262014; }
.dark .card { background: var(--night2); box-shadow: none; }
.card .num { font-family: 'Space Grotesk', Arial, sans-serif; font-size: 96px; line-height: 1.05; font-weight: 700; color: var(--bluedeep); }
.dark .card .num { color: var(--blue); }
.card .lbl { font-size: 32px; line-height: 1.35; color: var(--soft); }
.dark .card .lbl { color: var(--softdark); }
.card .ttl { font-family: 'Space Grotesk', Arial, sans-serif; font-size: 40px; line-height: 1.2; font-weight: 700; color: var(--ink); }
.dark .card .ttl { color: var(--cream); }
.row { display: flex; flex-direction: row; gap: 32px; }
.row > .card { flex: 1; }
.tag { font-size: 24px; font-weight: 700; letter-spacing: 2px; text-transform: uppercase; color: var(--amberdeep); }
.dark .tag { color: var(--amber); }

/* readout rows */
.read { display: flex; flex-direction: row; justify-content: space-between; align-items: center;
  font-size: 26px; padding: 12px 20px; border-radius: 14px; background: #EFE8DA; }
.read .ok { font-weight: 700; color: var(--green); }
.read .bad { font-weight: 700; color: #A3401C; }

/* bar chart */
.bars { display: flex; flex-direction: column; gap: 44px; }
.brow { display: flex; flex-direction: row; align-items: center; gap: 24px; }
.bname { width: 420px; font-size: 32px; font-weight: 600; line-height: 1.2; }
.btrack { width: 960px; height: 72px; position: relative; }
.bar { position: absolute; left: 0; top: 0; height: 72px; border-radius: 0 12px 12px 0; transform-origin: left center;
  animation: growx 1000ms cubic-bezier(.2,.7,.2,1) both; animation-delay: calc(400ms + var(--i, 0) * 180ms); }
@keyframes growx { from { transform: scaleX(0); } }
.bval { font-family: 'Space Grotesk', Arial, sans-serif; font-size: 48px; font-weight: 700; width: 200px; }
.col { position: absolute; bottom: 0; width: 34px; border-radius: 8px 8px 0 0; transform-origin: center bottom;
  animation: growy 700ms cubic-bezier(.2,.7,.2,1) both; animation-delay: calc(300ms + var(--i, 0) * 140ms); }
@keyframes growy { from { transform: scaleY(0); } }

/* big statements */
.big { font-family: 'Space Grotesk', Arial, sans-serif; font-size: 200px; line-height: 1; font-weight: 700; color: var(--amber); }
.alarm { font-size: 28px; font-weight: 700; color: var(--ink); background: var(--amber); padding: 10px 24px; border-radius: 40px;
  animation: blink 1200ms ease 1800ms 3 alternate both; }
@keyframes blink { from { opacity: 0.35; } }
.pill { font-size: 28px; font-weight: 700; background: var(--ink); color: var(--cream); padding: 14px 28px; border-radius: 40px; }
.source { font-size: 24px; color: var(--soft); }
.dark .source { color: var(--softdark); }
table.t { font-size: 34px; color: var(--ink); width: 1664px; }
"""


def potatoes(n_visible=6):
    """12 potatoes, 280 px apart, pattern of 6 repeated, so the loop has no visible jump."""
    pattern = ["h", "rot", "h", "h", "scab", "h"]
    out = []
    for i in range(-6, 6):
        kind = pattern[i % 6]
        left = 40 + i * 280
        spots = ""
        if kind == "rot":
            spots = ('<div class="spot" style="left:58px;top:20px;width:44px;height:32px;opacity:0.9"></div>'
                     '<div class="spot" style="left:30px;top:52px;width:18px;height:14px;opacity:0.7"></div>')
        elif kind == "scab":
            spots = ('<div class="spot" style="left:28px;top:24px;width:14px;height:12px"></div>'
                     '<div class="spot" style="left:62px;top:40px;width:16px;height:12px"></div>'
                     '<div class="spot" style="left:88px;top:22px;width:12px;height:10px"></div>'
                     '<div class="spot" style="left:46px;top:60px;width:12px;height:10px"></div>')
        out.append(f'<div class="potato" style="left:{left}px">{spots}</div>')
    return "".join(out)


def belt(left, top, width, height=150):
    return (f'<div class="belt" id="belt" style="left:{left}px;top:{top}px;width:{width}px;height:{height}px">'
            f'<div class="tread"></div>{potatoes()}</div>')


def camera(left, top, fog=False, w=220, h=280):
    fog_el = ""
    if fog:
        fog_el = ('<circle cx="110" cy="122" r="44" fill="#E8EDEA" opacity="0.75">'
                  '<animate attributeName="opacity" from="0" to="0.75" dur="900ms" begin="900ms"/></circle>')
    label = "A camera above the belt" + (", its lens fogged and blurred" if fog else ", scanning each potato")
    return f'''<svg id="cam" aria-label="{label}" style="position:absolute;left:{left}px;top:{top}px;width:{w}px;height:{h}px" width="{w}" height="{h}" viewBox="0 0 220 280">
<defs><linearGradient id="beam" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#6FB7D6" stop-opacity="0.85"/><stop offset="1" stop-color="#6FB7D6" stop-opacity="0.05"/></linearGradient></defs>
<polygon points="86,150 134,150 210,280 10,280" fill="url(#beam)" opacity="0.7"><animate attributeName="opacity" values="0.35;0.9;0.35" dur="1600ms" begin="0s" repeatCount="indefinite"/></polygon>
<rect x="98" y="0" width="24" height="60" rx="6" fill="#7C8A80"/>
<rect x="22" y="56" width="176" height="110" rx="22" fill="#26332B" stroke="#6FB7D6" stroke-width="4"/>
<circle cx="110" cy="122" r="44" fill="#0E1612" stroke="#6FB7D6" stroke-width="8"/>
<circle cx="110" cy="122" r="18" fill="#2B5D74"/>
<circle cx="124" cy="108" r="7" fill="#DDEFF6"/>
<circle cx="174" cy="76" r="8" fill="#E0952F"/>
{fog_el}
</svg>'''


S = {}

S["cover"] = f'''<section id="cover" class="dark" data-transition="magic">
<p class="eyebrow rise" style="--i:0">Vision-based potato inspection</p>
<h1 class="rise" style="--i:1;width:1240px">When the camera drifts, not the potatoes</h1>
<p class="lead rise" style="--i:2;width:1150px">How to stop false alarms from wasting good potatoes, without missing real rot.</p>
<p class="small rise" style="--i:3">Amjaad Afana · Sarah Alzahrani</p>
{belt(128, 780, 1664)}
{camera(1420, 520)}
<aside>Opening: every potato line that uses a camera trusts what the camera sees. Our project asks what happens to the factory when the camera, not the potatoes, changes, and how to keep both waste and cost down.</aside>
</section>'''

S["waste"] = '''<section id="waste">
<p class="eyebrow rise" style="--i:0">Why it matters</p>
<h2 class="rise" style="--i:1;width:1500px">Every wrong call on a potato line costs food and money</h2>
<div class="row" style="margin-top:24px">
<div class="card rise" style="--i:2"><p class="num" style="color:#9A5A0E">14%</p><p class="lbl">of the world’s food is lost between harvest and retail (FAO, 2019).</p></div>
<div class="card rise" style="--i:3"><p class="tag">Missed defect</p><p class="ttl">One rotten tuber goes unnoticed</p><p class="lbl">Soft rot spreads through a storage bin, and a whole lot is lost.</p></div>
<div class="card rise" style="--i:4"><p class="tag">False alarm</p><p class="ttl">A healthy lot is flagged</p><p class="lbl">The line stops; good potatoes are held, re-sorted or thrown away.</p></div>
</div>
<p class="source fadein" style="--i:6">Our goal: fewer needless stops and discarded lots, while still catching real rot.</p>
<aside>Two kinds of cost. Missing rot loses whole lots in storage. False alarms stop the line and waste good potatoes. A useful monitor must keep both low. Source for 14%: FAO, The State of Food and Agriculture 2019.</aside>
</section>'''

S["line"] = f'''<section id="line" data-transition="magic">
<p class="eyebrow rise" style="--i:0">How factories inspect today</p>
<h2 class="rise" style="--i:1">A camera reads every potato</h2>
<p class="body rise" style="--i:2;width:1050px">A model (MobileNetV2) labels each tuber. A control chart watches the defect rate of every batch of 50 and raises an alarm when it rises.</p>
{belt(128, 720, 1050)}
{camera(430, 450)}
<div class="card" style="position:absolute;left:1260px;top:330px;width:532px;padding:32px;gap:14px">
<p class="tag">Model output</p>
<div class="read fadein" style="--i:4"><span>Tuber 1</span><span class="ok">healthy</span></div>
<div class="read fadein" style="--i:5"><span>Tuber 2</span><span class="bad">dry rot</span></div>
<div class="read fadein" style="--i:6"><span>Tuber 3</span><span class="ok">healthy</span></div>
<div class="read fadein" style="--i:7"><span>Tuber 4</span><span class="ok">healthy</span></div>
<div class="read fadein" style="--i:8"><span>Tuber 5</span><span class="bad">scab</span></div>
<p class="ttl fadein" style="--i:10;font-size:30px">Batch: 5 of 50 defective = 10%</p>
</div>
<aside>This is the standard design: classify every tuber, count the defects in each batch of 50, and put that rate on a control chart. In our tests the in-control rate is 10% defective.</aside>
</section>'''

cols = []
vals = [10, 12, 9, 11, 78, 82, 76, 84, 80, 79]
for k, v in enumerate(vals):
    color = "#6FB7D6" if k < 4 else "#E0952F"
    h = int(v * 3.0)
    cols.append(f'<div class="col" style="--i:{k};left:{20 + k * 44}px;height:{h}px;background:{color}"></div>')
S["drift"] = f'''<section id="drift" class="dark drift">
<p class="eyebrow rise" style="--i:0">The problem</p>
<h2 class="rise" style="--i:1">The camera blurs. The chart cries wolf.</h2>
<p class="body rise" style="--i:2;width:1050px">No potato changed, yet healthy tubers now look defective. Under blur or a new background or phone, the chart raised <b style="color:#E0952F">66–68 false alarms per 100 batches</b>: about two in every three.</p>
{belt(128, 720, 1050)}
{camera(430, 450, fog=True)}
<div class="card" style="position:absolute;left:1260px;top:370px;width:532px;padding:32px">
<p class="tag">Defect rate per batch</p>
<div style="position:relative;width:468px;height:300px;margin-top:20px">{''.join(cols)}
<div style="position:absolute;left:186px;top:0px;width:3px;height:300px;background:#C3D0C6"></div></div>
<p class="alarm" style="align-self:flex-start;margin-top:20px">ALARM: camera, not potatoes</p>
<p class="small" style="margin-top:12px">Illustration, not measured data</p>
</div>
<aside>Same line, same potatoes. Only the camera changed: blur, a new background, or a second phone. The classifier now calls many healthy tubers defective, so the batch defect rate jumps and the chart alarms in two of every three batches. The bars on the right are an illustration; the 66–68 figure is our measured result with MobileNetV2.</aside>
</section>'''

S["cost"] = '''<section id="cost">
<p class="eyebrow rise" style="--i:0">What a false alarm costs</p>
<h2 class="rise" style="--i:1">Each false alarm stops good potatoes</h2>
<div class="row" style="align-items:stretch">
<div class="card rise" style="padding:32px;--i:2"><x-icon name="Warning" style="color:#9A5A0E;width:56px;height:56px"></x-icon><p class="ttl">The line stops</p><p class="lbl">The lot is held for checking.</p></div>
<div class="card rise" style="padding:32px;--i:3"><x-icon name="Clock" style="color:#9A5A0E;width:56px;height:56px"></x-icon><p class="ttl">Good potatoes are re-sorted or discarded</p><p class="lbl">Time, labour and food are lost.</p></div>
<div class="card rise" style="padding:32px;--i:4"><x-icon name="Users" style="color:#9A5A0E;width:56px;height:56px"></x-icon><p class="ttl">Workers learn to ignore alarms</p><p class="lbl">The next real rot slips through.</p></div>
</div>
<div class="row rise" style="--i:5;align-items:stretch">
<div class="card" style="background:#17211B;padding:32px"><p class="num" style="color:#E0952F">2 in 3</p><p class="lbl" style="color:#C3D0C6">batches flagged when the camera blurs</p></div>
<div class="card" style="background:#17211B;padding:32px"><p class="num" style="color:#6FB7D6">1 in 85</p><p class="lbl" style="color:#C3D0C6">batches flagged with a healthy camera (measured)</p></div>
</div>
<p class="source fadein" style="--i:7">We count alarms, not money: the cost of one alarm depends on the plant.</p>
<aside>Why false alarms matter for cost: each one stops a lot that was fine. If they become routine, people stop trusting the system, which is how real rot gets through. All monitors were set to one false alarm per 200 healthy batches; with real images the classifier chart measured 1.18 per 100, about 1 in 85.</aside>
</section>'''

S["question"] = '''<section id="question" class="accent">
<p class="eyebrow fadein" style="--i:0;color:#1B2620">Our question</p>
<h1 class="rise" style="--i:1;width:1500px">Did the potatoes change, or did the camera?</h1>
<p class="lead rise" style="--i:2;color:#1B2620;width:1400px">A useful monitor must tell a real rise in defects from a change in the images, and say which one happened.</p>
<aside>In machine-learning terms: a real rise in defects is label shift; a change in the images is covariate shift. A defect-rate chart cannot tell them apart. We built and tested monitors that try.</aside>
</section>'''

S["system"] = f'''<section id="system">
<p class="eyebrow rise" style="--i:0">Our system</p>
<h2 class="rise" style="--i:1">Read each tuber, then watch each batch</h2>
<img class="fadein" style="--i:2;width:1394px;height:640px;object-fit:contain;align-self:center" src="{ARCH}" alt="Layered architecture: data, Layer 1 classifiers per tuber, Layer 2 monitors per batch of 50, cause attribution and alert">
<aside>Layer 1 classifies each tuber: classical models, a CNN trained from scratch, and a fine-tuned MobileNetV2, trained on 3,859 PotatoCare images. Layer 2 watches batches of 50 tubers. The image changes we test are blur, brightness and two cross-dataset shifts: a new background and a second phone.</aside>
</section>'''

mons = [("M0", "Classifier chart", "Charts the predicted defect rate. Fast, but trusts the camera."),
        ("M2", "Shift-aware", "Adds an image-drift test and a 50-tuber spot-check, and names the cause."),
        ("Rule", "Camera health", "Pauses product alarms when a spot-check says the camera is unreliable."),
        ("Labels", "Hand check", "Labels 10 tubers per batch by hand. No camera at all."),
        ("Oracle", "Perfect knowledge", "Knows the true rate. A reference only: no factory has it.")]
cards = "".join(f'<div class="card rise" style="--i:{k + 2};padding:32px"><p class="tag">{a}</p><p class="ttl">{b}</p><p class="lbl" style="font-size:28px">{c}</p></div>'
                for k, (a, b, c) in enumerate(mons))
S["monitors"] = f'''<section id="monitors">
<p class="eyebrow rise" style="--i:0">Five ways to watch the line</p>
<h2 class="rise" style="--i:1">We compared five monitors on equal terms</h2>
<div class="row" style="gap:24px;align-items:stretch">{cards}</div>
<p class="body fadein" style="--i:8">All five are set to the same budget: one false alarm per 200 healthy batches.</p>
<aside>M0 is what factories use today. M2 is our shift-aware monitor, planned before the experiments. The camera-health rule was added after the first results. The hand-check chart is a simple baseline the instructor asked for. The oracle shows the best possible result.</aside>
</section>'''

S["layer1"] = '''<section id="layer1" class="dark">
<p class="eyebrow rise" style="--i:0">Results · the classifiers</p>
<h2 class="rise" style="--i:1">The most accurate model is not the most robust</h2>
<div class="row" style="align-items:stretch">
<div class="card rise" style="--i:2"><p class="num">0.925</p><p class="lbl">macro-F1 of MobileNetV2, the best model we trained.</p></div>
<div class="card rise" style="--i:3"><p class="num" style="color:#E0952F;font-size:80px">0.01 → 0.87</p><p class="lbl">its false-positive rate on healthy tubers when the image is blurred.</p></div>
<div class="card rise" style="--i:4"><p class="num">0.01</p><p class="lbl">a small CNN’s rate under the same blur, but its macro-F1 is only 0.60.</p></div>
</div>
<p class="body fadein" style="--i:6">Which image change is dangerous depends on the classifier.</p>
<aside>MobileNetV2 without augmentation reached 0.925; with augmentation 0.913. Blur breaks MobileNetV2; brightness breaks the best classical model, an SVM, whose false-positive rate rose to 0.44. The CNN trained from scratch ignores blur but is weak overall.</aside>
</section>'''

bars = [("Classifier chart (M0)", 67.15, "#E0952F", "67"), ("Shift-aware (M2)", 31.33, "#1F6684", "31"),
        ("M2 + camera rule", 0.66, "#1F6684", "0.66"), ("Hand check, 10 per batch", 0.48, "#3F7D4E", "0.48"),
        ("Oracle (not usable)", 0.52, "#8A948D", "0.52")]
brows = "".join(
    f'<div class="brow"><p class="bname">{n}</p><div class="btrack"><div class="bar" style="--i:{k};width:{max(10, round(v / 70 * 960))}px;background:{c}"></div></div><p class="bval fadein" style="--i:{k + 4}">{lab}</p></div>'
    for k, (n, v, c, lab) in enumerate(bars))
S["falsealarms"] = f'''<section id="falsealarms">
<p class="eyebrow rise" style="--i:0">Result 1 · false alarms</p>
<h2 class="rise" style="--i:1">Only the camera rule and hand checks stay calm</h2>
<div class="bars" style="margin-top:16px">{brows}</div>
<p class="source fadein" style="--i:9">False product alarms per 100 batches, mean of blur and two cross-dataset shifts (MobileNetV2, EWMA chart, 500 streams each).</p>
<aside>Under a harmful image change, the classifier chart alarms in about 67 of 100 batches. Our shift-aware monitor halves that to 31. The camera rule and the hand-check chart bring it down to about 0.5, the same as the oracle. But the next slide shows what the camera rule pays for this.</aside>
</section>'''

S["missed"] = '''<section id="missed" class="dark">
<p class="eyebrow rise" style="--i:0">Result 2 · missed defects</p>
<h2 class="rise" style="--i:1">Pausing the alarm hides the rot</h2>
<div class="row" style="align-items:stretch;margin-top:16px">
<div class="card rise" style="--i:2"><p class="big">77%</p><p class="lbl">of real defect rises missed by the camera rule when they start together with the image change (72–81%).</p></div>
<div class="card rise" style="--i:3"><p class="big">99%</p><p class="lbl">missed when the image changed first and the defects came later (95–100%).</p></div>
<div class="card rise" style="--i:4"><p class="big" style="color:#6FB7D6">≈0%</p><p class="lbl">missed by the hand-check chart (0.1% at most). M2 also misses none, but only because it alarms in about 1 of 3 batches.</p></div>
</div>
<aside>The camera rule removes false alarms by switching off product monitoring: after a harmful image change it was paused in about 99% of the remaining batches. So when real defects rise at the same time, nobody is told. For a factory, this is the expensive mistake: rotten lots go into storage.</aside>
</section>'''

S["delay"] = '''<section id="delay">
<p class="eyebrow rise" style="--i:0">Result 3 · delay and labelling cost</p>
<h2 class="rise" style="--i:1">The hand check is slower, not blind</h2>
<table class="t fadein" style="--i:2">
<tr><th style="width:34%">Monitor</th><th>Batches to catch a +10-point rise</th><th>Hand-labelled tubers per 100 batches</th><th>Rises missed after an image change</th></tr>
<tr><td>Classifier chart (M0)</td><td>1.3</td><td>0</td><td>0%*</td></tr>
<tr><td>Shift-aware (M2)</td><td>2.2</td><td>388</td><td>0%</td></tr>
<tr><td>M2 + camera rule</td><td>2.2</td><td>868</td><td style="color:#A3401C;font-weight:700">72–81%</td></tr>
<tr><td style="font-weight:700">Hand check, 10 per batch</td><td style="font-weight:700">6.4</td><td>1,000</td><td style="font-weight:700">0.1%</td></tr>
<tr><td>Oracle (not usable)</td><td>1.7</td><td>–</td><td>0%</td></tr>
</table>
<p class="source fadein" style="--i:4">* M0 misses nothing only because it alarms in most batches. Healthy camera for the delay column.</p>
<aside>The price of the safety net is time and labels. The hand-check chart needs about 6 batches to confirm a 10-point rise, against about 2 for the camera charts, and it labels 10 of 50 tubers per batch. But it never raises a camera false alarm and almost never misses a real rise.</aside>
</section>'''

S["streams"] = f'''<section id="streams">
<p class="eyebrow rise" style="--i:0">Two streams, batch by batch</p>
<h2 class="rise" style="--i:1">What the monitors saw on the line</h2>
<img class="fadein" style="--i:2;width:1560px;height:637px;object-fit:contain;align-self:center;background:#FBF8F1;border-radius:16px" src="{STREAMS}" alt="Two example streams with an image change followed by a 10-point defect rise: brightness, where M2 raises more false alarms than M0, and blur, where M0 alarms in every batch and the camera rule pauses product monitoring">
<aside>Left: brightness. M2 raised 10 false alarms before the real change, M0 only 4. Right: blur. M0 alarms in every batch. The camera rule calls the change imaging and pauses product monitoring, so the later defect rise is never reported.</aside>
</section>'''

S["recipe"] = f'''<section id="recipe" class="dark">
<p class="eyebrow rise" style="--i:0">What factories should do</p>
<h2 class="rise" style="--i:1;width:1500px">Keep the fast camera. Add a small hand-checked safety net.</h2>
{belt(128, 720, 1050)}
{camera(300, 450)}
<div class="card fadein" style="--i:3;position:absolute;left:720px;top:470px;width:340px;padding:28px;gap:10px;align-items:center">
<x-icon name="CheckCircle" style="color:#6FB7D6;width:64px;height:64px"></x-icon>
<p class="ttl" style="text-align:center">Hand check</p>
<p class="lbl" style="text-align:center;font-size:26px">10 of every 50 tubers</p>
</div>
<div style="position:absolute;left:1260px;top:470px;width:532px;display:flex;flex-direction:column;gap:28px">
<div class="rise" style="--i:4;display:flex;flex-direction:row;gap:20px"><x-icon name="Check" style="color:#6FB7D6;width:44px;height:44px"></x-icon><p class="body" style="width:460px">No camera false alarms: about 0.5 per 100 batches</p></div>
<div class="rise" style="--i:5;display:flex;flex-direction:row;gap:20px"><x-icon name="Check" style="color:#6FB7D6;width:44px;height:44px"></x-icon><p class="body" style="width:460px">Real defect rises still caught</p></div>
<div class="rise" style="--i:6;display:flex;flex-direction:row;gap:20px"><x-icon name="Clock" style="color:#E0952F;width:44px;height:44px"></x-icon><p class="body" style="width:460px">Cost: hand labels, and 2–3 times slower to confirm a rise</p></div>
</div>
<aside>Our recommendation: do not switch the camera chart off and do not trust it alone. Run it for speed, and keep a small hand-checked sample per batch as the safety net. That avoids stopping the line for camera faults, which saves good potatoes, and it still catches real rot.</aside>
</section>'''

S["limits"] = '''<section id="limits">
<p class="eyebrow rise" style="--i:0">Honest limits</p>
<h2 class="rise" style="--i:1">What we have not shown yet</h2>
<div class="row" style="flex-wrap:wrap;gap:24px">
<div class="card rise" style="--i:2;flex:1 1 700px"><p class="ttl">Streams are simulated</p><p class="lbl">Re-sampled from public potato images, not filmed on a working line.</p></div>
<div class="card rise" style="--i:3;flex:1 1 700px"><p class="ttl">One training run</p><p class="lbl">The monitoring results use one MobileNetV2 seed.</p></div>
<div class="card rise" style="--i:4;flex:1 1 700px"><p class="ttl">The camera rule came late</p><p class="lbl">Designed after the first results, and it failed on JPEG compression.</p></div>
<div class="card rise" style="--i:5;flex:1 1 700px"><p class="ttl">Money is not measured</p><p class="lbl">We count alarms and misses; the saving per plant is the next step.</p></div>
</div>
<p class="pill fadein" style="--i:7;align-self:flex-start">Next: a pilot on a real potato line</p>
<aside>We are clear about what this study does not show. The next step is a pilot on a real line, where false alarms and lost lots can be counted in riyals.</aside>
</section>'''

S["thanks"] = f'''<section id="thanks" class="dark">
<h1 class="rise" style="--i:0">Thank you</h1>
<p class="lead rise" style="--i:1;width:1500px">A change in the images can give false alarms about the potatoes. Keep a small hand-checked sample as the safety net.</p>
<p class="small rise" style="--i:2">Code and results: <a href="https://github.com/engAmjaadtec/potato-shift-monitor" style="color:#6FB7D6">github.com/engAmjaadtec/potato-shift-monitor</a></p>
<p class="small rise" style="--i:3">Amjaad Afana · Sarah Alzahrani</p>
{belt(128, 780, 1664)}
<aside>Thank you. Questions are welcome.</aside>
</section>'''

(ROOT / "deck.json").write_text(json.dumps(deck, indent=1))
(ROOT / "deck.css").write_text(CSS.strip() + "\n")
for k, v in S.items():
    (ROOT / "slides" / f"{k}.html").write_text(v.strip() + "\n")
print("wrote", len(S), "slides")
