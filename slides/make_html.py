"""Turns the deck files into one self-contained HTML page that presents in any browser.

Keys: right arrow / space / click = next, left arrow = back, F = full screen. Animations play on each slide,
and the belt and camera glide from one slide to the next (as in the Slides deck).
"""
import base64
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
P = HERE / "project"
FIG = Path("/home/claude/repo/results/figures")
BLOBS = {
    "/_blob/2ced9d881c65707b2675132c5948d242": FIG / "F1_architecture.png",
    "/_blob/0fb75da8354c88235e0d57055fad9a17": FIG / "F3_example_streams.png",
}

ICONS = {  # simple line icons (24x24 grid), drawn in the current colour
    "Warning": '<path d="M12 3 2 21h20L12 3z"/><path d="M12 10v5"/><circle cx="12" cy="18" r="0.6"/>',
    "Clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "Users": '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20c0-3.6 2.9-6 6.5-6s6.5 2.4 6.5 6"/><circle cx="17" cy="9" r="2.6"/><path d="M16 14.2c3 .2 5.5 2.4 5.5 5.8"/>',
    "Check": '<path d="M4 12.5 9.5 18 20 6"/>',
    "CheckCircle": '<circle cx="12" cy="12" r="9"/><path d="M7.5 12.5 10.5 15.5 16.5 9"/>',
}


def icon(m):
    name, style = m.group(1), m.group(2)
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true" style="{style};flex:none">{ICONS[name]}</svg>')


deck = json.loads((P / "deck.json").read_text())
css = (P / "deck.css").read_text()
slides = []
for sid in deck["order"]:
    h = (P / "slides" / f"{sid}.html").read_text()
    h = re.sub(r'<x-icon name="(\w+)" style="([^"]*)"></x-icon>', icon, h)
    h = re.sub(r"<aside>.*?</aside>", "", h, flags=re.S)
    for blob, f in BLOBS.items():
        h = h.replace(blob, "data:image/png;base64," + base64.b64encode(f.read_bytes()).decode())
    slides.append(h)
assert "<x-" not in "".join(slides)

fonts = "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400..700&family=Inter:wght@400;600;700&display=swap"
page = f"""<!DOCTYPE html>
<html lang="en" class="no-js"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>{deck['title']}</title>
<link rel="stylesheet" href="{fonts}">
<style>
html, body {{ margin: 0; height: 100%; background: #0B100D; overflow: hidden; cursor: pointer; -webkit-tap-highlight-color: transparent; touch-action: manipulation; }}
.no-js #stage, .no-js #nav, .no-js #turn, .no-js #hint, .no-js #bar {{ display: none !important; }}
@media (pointer: coarse) {{ #hint {{ display: none; }} }}
#nojs {{ display: none; color: #F6F1E6; font: 18px/1.5 Arial, sans-serif; padding: 32px; }}
.no-js #nojs {{ display: block; }}
#nav {{ position: fixed; bottom: 12px; left: 50%; transform: translateX(-50%); display: flex; gap: 12px; z-index: 5; }}
#nav button {{ font: 600 18px Arial, sans-serif; color: #F6F1E6; background: #2E3B3399; border: 0; border-radius: 20px; width: 52px; height: 40px; opacity: 0.8; cursor: pointer; }}
#turn {{ display: none; position: fixed; top: 10px; left: 50%; transform: translateX(-50%); font: 14px Arial, sans-serif; color: #17211B; background: #E0952F; padding: 6px 14px; border-radius: 16px; z-index: 5; }}
@media (orientation: portrait) and (max-width: 900px) {{ #turn {{ display: block; }} }}
#stage {{ position: fixed; left: 50%; top: 50%; width: 1920px; height: 1080px; transform-origin: 0 0; }}
#stage > section {{ position: absolute; left: 0; top: 0; width: 1920px; height: 1080px; display: none; overflow: hidden; }}
#stage > section.on {{ display: flex; animation: slidein 500ms ease both; }}
@keyframes slidein {{ from {{ opacity: 0; }} }}
#bar {{ position: fixed; left: 0; bottom: 0; height: 4px; background: #E0952F; transition: width 300ms; }}
#hint {{ position: fixed; right: 16px; bottom: 12px; font: 13px Arial, sans-serif; color: #7E8A82; }}
{css}
</style></head>
<body>
<div id="stage">
{chr(10).join(slides)}
</div>
<div id="bar"></div><div id="hint">← → to move · F for full screen</div>
<div id="nav"><button id="prev" aria-label="Previous slide">‹</button><button id="next" aria-label="Next slide">›</button></div>
<div id="turn">Turn your phone sideways for a bigger view</div>
<div id="nojs">This presentation needs JavaScript. If you opened the file in a preview, open it in Safari or Chrome instead, or use the link: https://engamjaadtec.github.io/potato-shift-monitor/slides.html</div>
<script>
document.documentElement.classList.remove('no-js');
const stage = document.getElementById('stage');
const S = [...stage.children];
let cur = 0;
function fit() {{
  const k = Math.min(innerWidth / 1920, innerHeight / 1080);
  stage.style.transform = `scale(${{k}}) translate(-960px, -540px)`;
}}
function box(el) {{ return {{x: el.offsetLeft, y: el.offsetTop, w: el.offsetWidth, h: el.offsetHeight}}; }}
function go(n) {{
  if (n < 0 || n >= S.length || n === cur) return;
  const from = S[cur], to = S[n];
  const prev = {{}};
  for (const id of ['belt', 'cam']) {{ const e = from.querySelector('#' + id); if (e) prev[id] = box(e); }}
  from.classList.remove('on');
  to.classList.add('on');
  if (Math.abs(n - cur) === 1) {{
    for (const id of ['belt', 'cam']) {{
      const e = to.querySelector('#' + id);
      if (!e || !prev[id]) continue;
      const a = prev[id], b = box(e);
      const sx = a.w / b.w, sy = a.h / b.h;
      e.animate([{{transformOrigin: '0 0', transform: `translate(${{a.x - b.x}}px, ${{a.y - b.y}}px) scale(${{sx}}, ${{sy}})`}},
                 {{transformOrigin: '0 0', transform: 'none'}}], {{duration: 900, easing: 'cubic-bezier(.3,.7,.2,1)'}});
    }}
  }}
  cur = n;
  document.getElementById('bar').style.width = ((cur + 1) / S.length * 100) + '%';
  history.replaceState(null, '', '#' + (cur + 1));
}}
addEventListener('keydown', e => {{
  if (['ArrowRight', 'PageDown', ' ', 'Enter'].includes(e.key)) go(cur + 1);
  else if (['ArrowLeft', 'PageUp', 'Backspace'].includes(e.key)) go(cur - 1);
  else if (e.key === 'Home') go(0);
  else if (e.key === 'End') go(S.length - 1);
  else if (e.key === 'f' || e.key === 'F') {{ document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen(); }}
}});
document.getElementById('prev').addEventListener('click', e => {{ e.stopPropagation(); go(cur - 1); }});
document.getElementById('next').addEventListener('click', e => {{ e.stopPropagation(); go(cur + 1); }});
let tx = null, ty = null, lastTouch = 0;
document.addEventListener('touchstart', e => {{ tx = e.touches[0].clientX; ty = e.touches[0].clientY; }}, {{passive: true}});
document.addEventListener('touchend', e => {{
  if (tx === null || e.target.closest('a, button')) return;
  const t = e.changedTouches[0], dx = t.clientX - tx, dy = t.clientY - ty; tx = null; lastTouch = Date.now();
  if (Math.abs(dx) > 40 && Math.abs(dx) > Math.abs(dy)) go(dx < 0 ? cur + 1 : cur - 1);
  else if (Math.abs(dx) < 10 && Math.abs(dy) < 10) go(t.clientX < innerWidth / 4 ? cur - 1 : cur + 1);
}}, {{passive: true}});
document.addEventListener('click', e => {{ if (Date.now() - lastTouch < 800 || e.target.closest('a, button')) return; go(e.clientX < innerWidth / 4 ? cur - 1 : cur + 1); }});
addEventListener('resize', fit);
fit();
const start = Math.max(0, Math.min(S.length - 1, (parseInt(location.hash.slice(1)) || 1) - 1));
S[start].classList.add('on'); cur = start;
document.getElementById('bar').style.width = ((cur + 1) / S.length * 100) + '%';
</script>
</body></html>
"""
out = HERE / "slides.html"
out.write_text(page)
print(out, len(page) // 1024, "KB")
