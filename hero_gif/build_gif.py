# Copyright (C) 2026 * Ltd. All rights reserved.
# author: Sanghyun Jo <shjo.april@gmail.com>

"""
Hero GIF (CPU only): compose assets/hero.gif from panels of the paper figures.

Five scenes: the problem (paper Fig. 1), one MoNuSeg training image through Step 1 (pixel-level cell propagation),
Step 2 (instance-level confidence scoring, with six of its instances) and Step 3 (recursive self-distillation),
and the results.
Every image, curve and number comes from panels/, samples/, results/, curves.csv and scenes.py in this folder,
so no model is needed.

    python hero_gif/build_gif.py                  # writes assets/hero.gif
    python hero_gif/build_gif.py --preview DIR    # writes every frame to DIR as a PNG instead

The committed GIF was rendered on Windows with Segoe UI. On other systems the script falls back to the
DejaVu Sans bundled with matplotlib: same layout, slightly different glyphs.
"""
import argparse
import csv
import json
import os
import runpy

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(ROOT, 'assets', 'hero.gif'))
ap.add_argument('--preview', metavar='DIR', help='write the frames as PNGs to DIR and skip the GIF')
args = ap.parse_args()

W, H = 1280, 960
TEAL, TEAL_BG, MINT_LINE = (0, 102, 102), (232, 245, 244), (150, 205, 200)
INK, MUTED, LINE, WHITE, GREY = (16, 24, 31), (91, 105, 117), (220, 229, 233), (255, 255, 255), (178, 188, 196)
TAB_DIM = (191, 217, 217)                                          # inactive scene tab
BASE = (0, 110, 175)                                               # existing models (SSA, PSM)
SOFT = (215, 238, 236)                                             # small text on a teal card
BLACK, CELL, EDGE, IGNORED = (0, 0, 0), (32, 167, 132), (245, 235, 67), (224, 224, 192)   # colours of the mask panels
M, TOP, NOTE_Y, MSG_Y = 24, 214, 938, 900                          # side margin · top of the panels · note · message
P, GAP, LOW = 400, 16, 640                                         # panel size · gap · top of the area under the panels
PX = [M + k * (P + GAP) for k in range(3)]
V = runpy.run_path(os.path.join(HERE, 'scenes.py'))['SCENES']
with open(os.path.join(HERE, 'curves.csv'), encoding='utf-8', newline='') as fh:      # one row per ground-truth cell, each column sorted
    rows = list(csv.DictReader(fh))
C = {'cells': len(rows), 'iou': {k: [float(r[k]) for r in rows] for k in rows[0]}}

WIN_FONTS = 'C:/Windows/Fonts'
FALLBACK = {'segoeui.ttf': 'DejaVuSans.ttf', 'seguisb.ttf': 'DejaVuSans-Bold.ttf', 'segoeuib.ttf': 'DejaVuSans-Bold.ttf'}


def F(name, size):
    path = os.path.join(WIN_FONTS, name)
    if not os.path.exists(path):
        import matplotlib
        path = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', FALLBACK[name])
    return ImageFont.truetype(path, size)


F_TITLE, F_BADGE, F_SUBT, F_TAB = F('segoeuib.ttf', 40), F('seguisb.ttf', 16), F('segoeui.ttf', 17), F('segoeuib.ttf', 16)
F_HEAD, F_H, F_HB = F('segoeuib.ttf', 22), F('segoeuib.ttf', 20), F('segoeuib.ttf', 17)
F_MSG, F_NOTE, F_TICK = F('segoeuib.ttf', 20), F('segoeui.ttf', 15), F('segoeui.ttf', 14)
F_NUM, F_BIG = F('segoeuib.ttf', 30), F('segoeuib.ttf', 34)


def logo(name, height):
    im = Image.open(os.path.join(HERE, 'logos', name)).convert('RGBA')
    return im.resize((round(im.width * height / im.height), height), Image.LANCZOS)


LOGO_L, LOGO_R = logo('ogq.png', 34), logo('snu.png', 52)          # affiliations in the order of the paper


def load(rel, size):
    return Image.open(os.path.join(ROOT, rel)).convert('RGB').resize(size, Image.LANCZOS)


def rrect(dr, box, r, fill=None, outline=None, width=1):
    dr.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


def text(dr, xy, s, font, fill, anchor='la', width=None):
    """Text that must fit into width; the build stops if it does not."""
    assert width is None or dr.textlength(s, font=font) <= width, s
    dr.text(xy, s, font=font, fill=fill, anchor=anchor)


def line(dr, y, s, font, fill):
    """One centered line; the build stops if it does not fit between the side margins."""
    text(dr, (W / 2, y), s, font, fill, 'mm', W - 2 * M)


def dashed(dr, x0, x1, y, col, on=7, off=5, width=2):
    x = x0
    while x < x1:
        dr.line((x, y, min(x + on, x1), y), fill=col, width=width)
        x += on + off


def canvas(scene, head, note):
    """White frame with the header: logos, title and venue, subtitle, scene tabs, the scene headline and its note."""
    im = Image.new('RGB', (W, H), WHITE); dr = ImageDraw.Draw(im)
    im.paste(LOGO_L, (34, 40 - LOGO_L.height // 2), LOGO_L)
    im.paste(LOGO_R, (W - 34 - LOGO_R.width, 40 - LOGO_R.height // 2), LOGO_R)
    tw = dr.textlength(V['title'], font=F_TITLE); bw = dr.textlength(V['badge'], font=F_BADGE) + 28
    x0 = (W - (tw + 14 + bw)) / 2
    dr.text((x0, 6), V['title'], font=F_TITLE, fill=TEAL)
    rrect(dr, (x0 + tw + 14, 22, x0 + tw + 14 + bw, 50), 14, fill=TEAL)
    dr.text((x0 + tw + 14 + bw / 2, 36), V['badge'], font=F_BADGE, fill=WHITE, anchor='mm')
    line(dr, 74, V['subtitle'], F_SUBT, MUTED)
    tabs = V['tabs']                                               # fixed position and size, only the current one is solid
    tw_ = (W - 2 * M - 16 * (len(tabs) - 1)) / len(tabs); x = M
    for i, t in enumerate(tabs):
        rrect(dr, (x, 96, x + tw_, 122), 8, fill=TEAL if i == scene else TAB_DIM)
        text(dr, (x + tw_ / 2, 109), t, F_TAB, WHITE if i == scene else TEAL, 'mm', tw_ - 16)
        x += tw_ + 16
    line(dr, 154, head, F_HEAD, INK)
    line(dr, NOTE_Y, note, F_NOTE, MUTED)
    return im, dr


def framed(im, dr, pic, x, y, col, width=3):
    im.paste(pic, (x, y))
    dr.rectangle((x - 2, y - 2, x + pic.width + 1, y + pic.height + 1), outline=col, width=width)


def panels(im, dr, items, shown, cols):
    """The three large panels of a scene: title above, picture or placeholder below."""
    for k, ((rel, title, hint), on, col) in enumerate(zip(items, shown, cols)):
        text(dr, (PX[k], TOP - 10), title, F_H, (col if col != LINE else MUTED) if on else GREY, 'ls', P)
        if on:
            framed(im, dr, load(rel, (P, P)), PX[k], TOP, col)
        else:
            rrect(dr, (PX[k], TOP, PX[k] + P - 1, TOP + P - 1), 10, fill=TEAL_BG, outline=MINT_LINE)
            dr.text((PX[k] + P / 2, TOP + P / 2), hint, font=F_HEAD, fill=MINT_LINE, anchor='mm')


def dash_path(pts, on, off):
    """Cut a polyline into the drawn pieces of a dashed line, measured along the path."""
    out, cur, draw, left = [], [pts[0]], True, on
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        seg = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        while seg > 1e-9:
            step = min(seg, left)
            x0, y0 = x0 + (x1 - x0) * step / seg, y0 + (y1 - y0) * step / seg
            seg -= step; left -= step
            if draw:
                cur.append((x0, y0))
            if left <= 1e-9:
                if draw and len(cur) > 1:
                    out.append(cur)
                draw = not draw; left = on if draw else off; cur = [(x0, y0)]
    return out + ([cur] if draw and len(cur) > 1 else [])


def swatch(dr, x, y, fill, outline=None):
    dr.rectangle((x, y - 7, x + 14, y + 7), fill=fill, outline=outline or fill)


def plot(im, box, curves, marks=(), ss=3):
    """Sorted IoU of every ground-truth cell. curves: (key, colour, dashed). The lines are drawn larger and scaled down."""
    x0, y0, x1, y1 = box
    dr = ImageDraw.Draw(im)
    n = C['cells']
    Y = lambda v: y1 - (y1 - y0) * v / 1.08
    X = lambda i: x0 + (x1 - x0) * i / (n - 1)
    for v, lab in ((0, '0'), (0.5, '0.5'), (1, '1')):
        dr.line((x0, Y(v), x1, Y(v)), fill=LINE)
        dr.text((x0 - 8, Y(v)), lab, font=F_TICK, fill=MUTED, anchor='rm')
    dr.text((x0 - 34, (y0 + y1) / 2 - 22), 'IoU', font=F_TICK, fill=MUTED, anchor='lm')
    dr.text(((x0 + x1) / 2, y1 + 14), 'ground-truth cells of the image, sorted by IoU', font=F_TICK, fill=MUTED, anchor='mm')
    for v, lab, col in marks:
        dashed(dr, x0, x1, Y(v), col)
        dr.text((x1 - 4, Y(v) - 11), lab, font=F_TICK, fill=col, anchor='rm')
    pad = 12
    layer = Image.new('RGBA', ((x1 - x0 + 2 * pad) * ss, (y1 - y0 + 2 * pad) * ss), (0, 0, 0, 0)); ld = ImageDraw.Draw(layer)
    for key, col, dash in curves:
        pts = [((X(i) - x0 + pad) * ss, (Y(v) - y0 + pad) * ss) for i, v in enumerate(C['iou'][key])]
        for c in dash_path(pts, 13 * ss, 8 * ss) if dash else [pts]:
            ld.line(c, fill=col + (255,), width=3 * ss, joint='curve')
    layer = layer.resize((x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), Image.LANCZOS)
    region = im.crop((x0 - pad, y0 - pad, x1 + pad, y1 + pad)).convert('RGBA')
    im.paste(Image.alpha_composite(region, layer).convert('RGB'), (x0 - pad, y0 - pad))


# ---------------------------------------------------------------- scene 1: the problem (paper Fig. 1)
def problem_frame(s):
    S = V['problem']
    im, dr = canvas(0, S['head'], S['note'])
    shown = [True, s >= 1, s >= 2]
    panels(im, dr, S['panels'], shown, [LINE, BASE, BASE])
    x, y = PX[0], LOW + 14                                         # how to read the masks
    rrect(dr, (x, y, x + P, y + 214), 12, fill=TEAL_BG, outline=MINT_LINE)
    text(dr, (x + 20, y + 30), 'How to read the masks', F_HB, INK, 'lm', P - 40)
    swatch(dr, x + 20, y + 72, CELL)
    text(dr, (x + 46, y + 72), 'cells predicted by the model', F_NOTE, INK, 'lm', P - 66)
    swatch(dr, x + 20, y + 108, BLACK, EDGE)
    dr.rectangle((x + 21, y + 102, x + 33, y + 114), outline=EDGE)
    text(dr, (x + 46, y + 108), 'boundaries of the ground-truth cells', F_NOTE, INK, 'lm', P - 66)
    dashed(dr, x + 16, x + 38, y + 144, TEAL, 6, 4)
    text(dr, (x + 46, y + 144), 'IoU = 1: an error-free instance', F_NOTE, INK, 'lm', P - 66)
    text(dr, (x + 20, y + 184), 'The ground truth is used only to measure the error.', F_TICK, MUTED, 'lm', P - 40)
    for k, key in enumerate(S['curves']):
        if key and shown[k]:
            text(dr, (PX[k], LOW + 22), 'IoU of every ground-truth cell: none reaches 1', F_HB, BASE, 'lm', P)
            plot(im, (PX[k] + 40, LOW + 48, PX[k] + P - 4, LOW + 196), [(key, BASE, False)], [(1, 'error-free (IoU = 1)', TEAL)])
            dr = ImageDraw.Draw(im)
    line(dr, MSG_Y, S['messages'][s], F_MSG, BASE if s else INK)
    return im


# ---------------------------------------------------------------- scene 2: Step 1, pixel-level cell propagation
def cards3(dr, cards, y, h, after):
    """One card under each panel: metric, value before (and after), description."""
    for k, (metric, a, b, desc) in enumerate(cards):
        x = PX[k]
        rrect(dr, (x, y, x + P, y + h), 12, fill=TEAL_BG, outline=MINT_LINE)
        text(dr, (x + P / 2, y + 32), metric, F_HB, INK, 'mm', P - 24)
        if after:
            wa, wr, wb = (dr.textlength(t, font=F_BIG) for t in (a, '  →  ', b))
            x0 = x + (P - wa - wr - wb) / 2
            dr.text((x0, y + 78), a, font=F_BIG, fill=BASE, anchor='lm')
            dr.text((x0 + wa, y + 78), '  →  ', font=F_BIG, fill=MUTED, anchor='lm')
            dr.text((x0 + wa + wr, y + 78), b, font=F_BIG, fill=TEAL, anchor='lm')
        else:
            dr.text((x + P / 2, y + 78), a, font=F_BIG, fill=BASE, anchor='mm')
        text(dr, (x + P / 2, y + h - 30), desc, F_NOTE, MUTED, 'mm', P - 24)


def propagation_frame(s):
    S = V['propagation']
    im, dr = canvas(1, S['head'], S['note'])
    panels(im, dr, S['panels'], [True, True, s >= 1], [LINE, BASE, TEAL])
    text(dr, (M, LOW + 30), S['caption'], F_HB, INK, 'lm', W - 2 * M)
    cards3(dr, S['cards'], LOW + 56, 156, s >= 1)
    line(dr, MSG_Y, S['messages'][s], F_MSG, TEAL if s else BASE)
    return im


# ---------------------------------------------------------------- scene 3: Step 2, instance-level confidence scoring
CROP, CGAP = 176, 8
SAMPLE_W = 3 * CROP + 2 * CGAP
SAMPLE_X = [(W - (2 * SAMPLE_W + 64)) // 2, (W - (2 * SAMPLE_W + 64)) // 2 + SAMPLE_W + 64]


def colourbar(im, dr, x, y, w=96, h=10):
    """Colour scale of the scored mask (matplotlib 'seismic'): 0 is dark blue, 1 is dark red."""
    stops = np.array([(0, 0, 76), (0, 0, 255), (255, 255, 255), (255, 0, 0), (128, 0, 0)], float)
    t = np.linspace(0, 4, w)
    i = np.minimum(t.astype(int), 3)
    row = stops[i] + (stops[i + 1] - stops[i]) * (t - i)[:, None]
    im.paste(Image.fromarray(np.repeat(row[None], h, 0).astype(np.uint8)), (x, y - h // 2))
    dr.rectangle((x - 1, y - h // 2 - 1, x + w, y + h // 2), outline=MUTED)
    dr.text((x - 6, y), '0', font=F_TICK, fill=MUTED, anchor='rm')
    dr.text((x + w + 6, y), '1', font=F_TICK, fill=MUTED, anchor='lm')
    dr.text((x - 22, y), 'IoU', font=F_TICK, fill=MUTED, anchor='rm')


def scoring_frame(s, pair, both=True, scored=False, pseudo=False):
    S = V['scoring']
    im, dr = canvas(2, S['head'], S['note'])
    panels(im, dr, S['panels'], [True, scored, pseudo], [TEAL, TEAL, TEAL])
    if scored:
        colourbar(im, dr, PX[1] + P - 96 - 18, TOP - 18)
    if pseudo:
        x = PX[2] + P
        text(dr, (x, TOP - 18), 'ignored', F_TICK, MUTED, 'rm')
        x -= dr.textlength('ignored', font=F_TICK) + 20
        swatch(dr, x, TOP - 18, IGNORED, GREY)
        text(dr, (x - 12, TOP - 18), 'accepted', F_TICK, MUTED, 'rm')
        x -= dr.textlength('accepted', font=F_TICK) + 12 + 20
        swatch(dr, x, TOP - 18, CELL)
    for j, (key, title) in enumerate(S['samples'][pair][:1 + both]):
        x, col = SAMPLE_X[j], (TEAL, MUTED)[j]
        text(dr, (x, LOW + 16), title, F_HB, col, 'lm', SAMPLE_W)
        for c, (name, label) in enumerate(S['crops']):
            cx = x + c * (CROP + CGAP)
            framed(im, dr, load('hero_gif/samples/%s_%s.png' % (key, name), (CROP, CROP)), cx, LOW + 32, col, 2)
            text(dr, (cx + CROP / 2, LOW + 32 + CROP + 14), label, F_TICK, MUTED, 'mm', CROP)
    line(dr, MSG_Y, S['messages'][s], F_MSG, INK if s == 1 else TEAL)
    return im


# ---------------------------------------------------------------- scene 4: Step 3, recursive self-distillation (paper Fig. 1)
def distillation_frame(s):
    S = V['distillation']
    im, dr = canvas(3, S['head'], S['note'])
    panels(im, dr, S['panels'], [True, s >= 1, s >= 2], [BASE, TEAL, TEAL])
    style = [(BASE, False), (TEAL, True), (TEAL, False)]
    box = (M + 40, LOW + 48, PX[1] + P - 4, LOW + 196)
    text(dr, (M, LOW + 22), 'IoU of every ground-truth cell', F_HB, INK, 'lm', 2 * P + GAP)
    plot(im, box, [(key, *style[k]) for k, (key, _) in enumerate(S['curves'][:s + 1])], [(0.8, 'confident: IoU ≥ 0.8', MUTED)])
    dr = ImageDraw.Draw(im)
    lx = box[2]                                                    # legend, right-aligned on the title row
    for k in reversed(range(s + 1)):
        (col, dash), label = style[k], S['curves'][k][1]
        dr.text((lx, LOW + 22), label, font=F_TICK, fill=INK, anchor='rm')
        lx -= dr.textlength(label, font=F_TICK) + 8
        if dash:
            dashed(dr, lx - 30, lx, LOW + 22, col, 8, 5, 3)
        else:
            dr.line((lx - 30, LOW + 22, lx, LOW + 22), fill=col, width=3)
        lx -= 30 + 22
    assert lx > M + dr.textlength('IoU of every ground-truth cell', font=F_HB)
    for k, (a, b, metric, before, after) in enumerate(S['cards'][:1 + (s >= 2)]):
        x, y = PX[2], LOW + 14 + k * 110
        full = s >= 2
        rrect(dr, (x, y, x + P, y + 100), 12, fill=TEAL_BG, outline=MINT_LINE)
        if full:
            wa, wr, wb = (dr.textlength(t, font=F_BIG) for t in (a, '  →  ', b))
            x0 = x + (P - wa - wr - wb) / 2
            dr.text((x0, y + 36), a, font=F_BIG, fill=BASE, anchor='lm')
            dr.text((x0 + wa, y + 36), '  →  ', font=F_BIG, fill=MUTED, anchor='lm')
            dr.text((x0 + wa + wr, y + 36), b, font=F_BIG, fill=TEAL, anchor='lm')
        else:
            dr.text((x + P / 2, y + 36), a, font=F_BIG, fill=BASE, anchor='mm')
        text(dr, (x + P / 2, y + 76), '%s · %s' % (metric, '%s → %s' % (before, after) if full else before), F_NOTE, MUTED, 'mm', P - 24)
    line(dr, MSG_Y, S['messages'][s], F_MSG, TEAL if s else BASE)
    return im


# ---------------------------------------------------------------- scene 5: results
TW, TH, TGAP = 198, 240, 8


def results_frame():
    R = V['results']
    im, dr = canvas(4, R['head'], R['note'])
    n = len(R['columns']); x0 = (W - (n * TW + (n - 1) * TGAP)) // 2
    span = {}
    for j, (suffix, title, group) in enumerate(R['columns']):
        x = x0 + j * (TW + TGAP)
        col = TEAL if suffix.startswith('coin') else BASE if suffix.startswith('ssa') else MUTED
        text(dr, (x + TW / 2, TOP - 8), title, F_HB, col, 'ms', TW)
        if group:
            span[group] = (min(span.get(group, (x, x))[0], x), x + TW)
        for r, image_id in enumerate(R['examples']):
            pic = load('hero_gif/results/%s_%s' % (image_id, suffix), (TW, TH))
            framed(im, dr, pic, x, TOP + r * (TH + TGAP), col if col != MUTED else LINE, 3 if col == TEAL else 2)
    for group, (a, b) in span.items():                             # which columns were trained with annotations
        col = TEAL if group == 'free' else MUTED
        dr.line((a, 188, b, 188), fill=col, width=2)
        text(dr, ((a + b) / 2, 178), R['groups'][group], F_TICK, col, 'mm', b - a)
    y = TOP + len(R['examples']) * (TH + TGAP) + 12
    k = len(R['cards']); cw = (W - 2 * M - 16 * (k - 1)) / k
    for j, (value, metric, desc) in enumerate(R['cards']):
        x = M + j * (cw + 16)
        rrect(dr, (x, y, x + cw, y + 130), 12, fill=TEAL_BG, outline=MINT_LINE)
        text(dr, (x + cw / 2, y + 38), value, F_BIG, TEAL, 'mm', cw - 16)
        text(dr, (x + cw / 2, y + 80), metric, F_HB, INK, 'mm', cw - 16)
        text(dr, (x + cw / 2, y + 106), desc, F_NOTE, MUTED, 'mm', cw - 16)
    line(dr, y + 130 + 30, R['line'], F_MSG, TEAL)
    return im


frames = []
add = lambda im, ms: frames.append((im, ms))
for s, ms in enumerate((1800, 2400, 3800)):
    add(problem_frame(s), ms)
for s, ms in enumerate((2200, 4000)):
    add(propagation_frame(s), ms)
add(scoring_frame(0, 0, both=False), 2400)                         # three pairs of scored instances, then the whole image
add(scoring_frame(1, 0), 2400)
add(scoring_frame(2, 1), 1400)
add(scoring_frame(3, 2), 1400)
add(scoring_frame(4, 2, scored=True), 2600)
add(scoring_frame(5, 2, scored=True, pseudo=True), 3800)
for s, ms in enumerate((2000, 2600, 4200)):
    add(distillation_frame(s), ms)
add(results_frame(), 6800)

# GIF palette: the flat UI colors, the mask colors and the main logo colors are reserved so text, masks and logos stay clean; the rest of each frame is quantized.
def logo_colors(im, n=10):
    flat = Image.new('RGB', im.size, WHITE); flat.paste(im, (0, 0), im)
    p = flat.quantize(colors=n, method=Image.MEDIANCUT).getpalette()[:3 * n]
    return [tuple(p[i:i + 3]) for i in range(0, len(p), 3)]


RESERVED = list(dict.fromkeys([TEAL, TEAL_BG, MINT_LINE, INK, MUTED, LINE, WHITE, BLACK, GREY, TAB_DIM, BASE, SOFT, CELL, EDGE, IGNORED]
                              + logo_colors(LOGO_L) + logo_colors(LOGO_R)))


def to_palette(f):
    k = len(RESERVED)
    q = f.quantize(colors=256 - k, method=Image.MEDIANCUT)
    p = (q.getpalette() or [])[:3 * (256 - k)]
    p = [v for c in RESERVED for v in c] + p + [0] * (3 * (256 - k) - len(p))
    pi = Image.new('P', (1, 1)); pi.putpalette(p)
    out = f.quantize(palette=pi, dither=Image.FLOYDSTEINBERG)
    idx, rgb = np.array(out), np.array(f.convert('RGB'))
    for j, col in enumerate(RESERVED):
        idx[(rgb == col).all(-1)] = j
    fixed = Image.frombytes('P', out.size, idx.astype(np.uint8).tobytes()); fixed.putpalette(p)
    return fixed


total_ms = sum(ms for _, ms in frames)
if args.preview:
    os.makedirs(args.preview, exist_ok=True)
    for i, (f, _) in enumerate(frames):
        f.save(os.path.join(args.preview, f'frame_{i:03d}.png'))
    json.dump([ms for _, ms in frames], open(os.path.join(args.preview, 'durations.json'), 'w'))
    print(f'{len(frames)} frames ({total_ms / 1000:.1f} s) written to {args.preview}')
else:
    before = open(args.out, 'rb').read() if os.path.exists(args.out) else None
    pal = [to_palette(f) for f, _ in frames]
    pal[0].save(args.out, save_all=True, append_images=pal[1:], duration=[ms for _, ms in frames], loop=0, optimize=True, disposal=1)
    after = open(args.out, 'rb').read()
    state = 'new file' if before is None else 'identical to the previous file' if before == after else 'differs from the previous file'
    print(f'{args.out}: {len(frames)} frames, {total_ms / 1000:.1f} s, {len(after) / 1e6:.1f} MB ({state})')
