"""Concise layered architecture for the paper (adapted from the instructor's draw.io example)."""
from xml.sax.saxutils import escape

F = "fontFamily=Helvetica;fontColor=#2B261F;html=1;"
cells, n = [], [0]


def nid():
    n[0] += 1
    return f"c{n[0]}"


def vertex(x, y, w, h, value="", style="", cid=None):
    cid = cid or nid()
    cells.append(f'<mxCell id="{cid}" value="{escape(value, {chr(34): "&quot;"})}" style="{F}{style}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return cid


def edge(src, tgt, value="", style="", pts=None):
    g = '<mxGeometry relative="1" as="geometry">'
    if pts:
        g += '<Array as="points">' + "".join(f'<mxPoint x="{a}" y="{b}"/>' for a, b in pts) + "</Array>"
    g += "</mxGeometry>"
    cells.append(f'<mxCell id="{nid()}" value="{escape(value)}" style="{F}fontSize=14;labelBackgroundColor=#FFFFFF;edgeStyle=orthogonalEdgeStyle;'
                 f'rounded=0;strokeColor=#4A4237;strokeWidth=1.5;endArrow=block;endFill=1;endSize=6;{style}" edge="1" parent="1" source="{src}" target="{tgt}">{g}</mxCell>')


def band(y, h, title, fill, stroke):
    vertex(8, y, 984, h, "", f"rounded=1;absoluteArcSize=1;arcSize=8;fillColor={fill};strokeColor={stroke};strokeWidth=1.2;")
    vertex(8, y, 128, h, title, f"rounded=1;absoluteArcSize=1;arcSize=8;fillColor={stroke};strokeColor={stroke};fontColor=#FFFFFF;fontSize=15;whiteSpace=wrap;spacing=4;")


def box(x, y, w, h, title, sub, stroke, fill="#FFFFFF", dashed=False):
    v = f"<b>{title}</b>" + (f"<br>{sub}" if sub else "")
    d = "dashed=1;dashPattern=3 2;" if dashed else ""
    return vertex(x, y, w, h, v, f"rounded=1;arcSize=8;fillColor={fill};strokeColor={stroke};strokeWidth=1.3;fontSize=14;whiteSpace=wrap;spacing=3;{d}")


def hexa(x, y, w, h, text, dashed=False):
    d = "dashed=1;dashPattern=4 3;" if dashed else ""
    return vertex(x, y, w, h, text, f"shape=hexagon;perimeter=hexagonPerimeter2;fixedSize=1;size=9;fillColor=#FFFFFF;strokeColor=#8A6D1F;strokeWidth=1.3;fontSize=14;whiteSpace=wrap;{d}")


def x_at(frac_x, x, w):  # exit/entry fraction for a vertical edge at absolute x
    return round((frac_x - x) / w, 4)


def vedge(src, sbox, tgt, tbox, xabs, value="", extra=""):
    sx, sw = sbox
    tx, tw = tbox
    edge(src, tgt, value, f"exitX={x_at(xabs, sx, sw)};exitY=1;exitDx=0;exitDy=0;entryX={x_at(xabs, tx, tw)};entryY=0;entryDx=0;entryDy=0;{extra}")


def hedge(src, tgt, value="", extra="", rev=False):
    a, b = ("0", "1") if rev else ("1", "0")
    edge(src, tgt, value, f"exitX={a};exitY=0.5;exitDx=0;exitDy=0;entryX={b};entryY=0.5;entryDx=0;entryDy=0;{extra}")


GREY = "#9A8F80"
# --- bands
band(8, 60, "<b>Data</b>", "#F4EEE4", "#6B4F36")
band(90, 64, "<b>Layer 1</b><br>per tuber", "#F8F0E3", "#9A6A3A")
band(178, 78, "<b>Layer 2</b><br>per batch of 50", "#EEF4E7", "#4E7A3F")
band(282, 66, "<b>Cause</b><br>attribution", "#F8F2DF", "#8A6D1F")
band(372, 56, "<b>Alert</b>", "#F2F0EA", "#3D3A2E")

# --- data
pc = box(150, 16, 430, 44, "PotatoCare v2", "3,859 images after de-duplication; group split 60/10/15/15", "#6B4F36")
dr = box(600, 16, 380, 44, "Imaging change (test only)", "5 corruptions &#215; 3 levels; cross-dataset shift", "#6B4F36", "#FBF8F2", True)
# --- layer 1
grp = vertex(144, 96, 842, 52, "", "rounded=1;arcSize=6;fillColor=none;strokeColor=#9A6A3A;dashed=1;dashPattern=1 3;")
cl = box(150, 100, 250, 44, "Classical models", "LR, SVM, RF, k-NN on colour, texture", "#9A6A3A")
mn = box(414, 100, 270, 44, "MobileNetV2", "ImageNet weights, top layers fine-tuned", "#9A6A3A", "#F0DEC4")
cn = box(698, 100, 282, 44, "CNN", "trained from scratch", "#9A6A3A")
# --- layer 2
ch = box(150, 186, 195, 62, "Defect-rate chart (EWMA)", "M0: <i>p&#770;<sub>t</sub></i> &#160; M1, M2: <i>p&#771;<sub>t</sub></i>", "#4E7A3F")
it = box(380, 186, 200, 62, "Input-drift test (M2)", "label-aware MMD,<br>last 4 batches", "#4E7A3F")
ref = box(600, 192, 380, 50, "Calibration split", "TPR, FPR, limits for ARL<sub>0</sub> = 200", "#4E7A3F", "#DDE9D1")
# --- decision
hr = hexa(150, 293, 120, 44, "Rate alarm?")
hi = hexa(320, 293, 120, 44, "Input alarm?")
sp = box(478, 290, 140, 50, "Spot-check", "k labelled tubers", "#8A6D1F", "#F2E3B6")
hj = hexa(660, 293, 145, 44, "TPR &#8722; FPR &#8805; 0.5?", dashed=True)
hb = hexa(838, 293, 142, 44, "Rate off target?")
# --- alerts
pr = box(150, 378, 220, 44, "Product", "defect rate changed", "#9B3D22", "#F3DDD2")
im = box(640, 378, 222, 44, "Imaging", "images changed*", "#5C6650", "#E5E9DD")
bo = box(874, 378, 106, 44, "Both", "rate + images", "#7A5A3A", "#EDE2D3")

# --- edges
vedge(pc, (150, 430), grp, (144, 842), 365)
vedge(dr, (600, 380), grp, (144, 842), 840, extra=f"strokeColor={GREY};")
vedge(cl, (150, 250), ch, (150, 195), 210, "predictions")
vedge(mn, (414, 270), it, (380, 200), 470, "embeddings")
hedge(ch, it, "<i>p&#771;<sub>t</sub></i>")
hedge(ref, it, rev=True)
vedge(ch, (150, 195), hr, (150, 120), 210)
vedge(it, (380, 200), hi, (320, 120), 400)
hedge(hi, hr, "no", rev=True)
hedge(hi, sp, "yes")
hedge(sp, hj)
hedge(hj, hb, "yes")
vedge(hr, (150, 120), pr, (150, 220), 210, "yes")
vedge(hj, (660, 145), im, (640, 222), 712, "no")
vedge(hb, (838, 142), im, (640, 222), 852, "no")
vedge(hb, (838, 142), bo, (874, 106), 935, "yes")
vedge_up = None
edge(sp, ref, "update TPR, FPR", f"exitX={x_at(608, 478, 140)};exitY=0;exitDx=0;exitDy=0;entryX={x_at(608, 600, 380)};entryY=1;entryDx=0;entryDy=0;dashed=1;dashPattern=6 4;strokeColor=#8A6D1F;labelBackgroundColor=#F8F2DF;align=left;spacingLeft=6;")

# --- legend
vertex(150, 440, 34, 16, "", "rounded=1;arcSize=8;fillColor=#FBF8F2;strokeColor=#6B4F36;dashed=1;dashPattern=3 2;")
vertex(190, 436, 230, 24, "used only for testing", "text;align=left;verticalAlign=middle;fontSize=14;")
vertex(400, 440, 36, 16, "", "shape=hexagon;perimeter=hexagonPerimeter2;fixedSize=1;size=6;fillColor=#FFFFFF;strokeColor=#8A6D1F;dashed=1;dashPattern=4 3;")
vertex(442, 436, 560, 24, "*exploratory camera-health rule: if TPR &#8722; FPR &lt; 0.5, product alarms are paused", "text;align=left;verticalAlign=middle;fontSize=14;")

xml = ('<mxfile host="app.diagrams.net"><diagram id="arch" name="Architecture"><mxGraphModel dx="1100" dy="700" grid="1" gridSize="2" guides="1" '
       'tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1000" pageHeight="470" math="0" shadow="0" background="#FFFFFF">'
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
open("architecture.drawio", "w").write(xml)
print(len(cells), "cells")
