"""Step 3b. Figure 1: an illustrated overview of the study (drawn icons, not box-and-arrow).
Replaced the old box-and-arrow Fig. 1 on 2 Dec 2026. Writes into publication/images:
    Fig1.tif (1200 dpi, RGB, LZW), Fig1.pdf (vector), Fig1_preview_600dpi.png (used by step 06)
Same journal rules as 03_make_figures.py: 174 mm wide, Arial 6.5-9 pt, Okabe-Ito colours, no title inside.
The six panels follow the introduction's story:
  a evidence (problem 3: no negatives)  b seven feature groups  c fair test (problem 1: leakage)
  d models vs paper count (problem 2: study bias)  e 3D structure test  f shortlist of 20
All numbers are typed in from publication/tables (Table 2, 3, 4, 6, 7, label_counts).
Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/03b_make_fig1.py"
"""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Ellipse, Circle, Rectangle, Polygon, Wedge)
from PIL import Image

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else Path(r"F:\Fly Longevity Gene Prediction")
OUT = (Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "publication") / "images"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 7, "pdf.fonttype": 42})
ORANGE, SKY, BLUE, VERM, GREEN, YELLOW, PURPLE = "#E69F00", "#56B4E9", "#0072B2", "#D55E00", "#009E73", "#F0E442", "#CC79A7"
INK, GREY, LGREY = "#222222", "#8C8C8C", "#D9D9D9"
PANEL = "#F7F7F7"

W, H = 174, 124                                   # mm
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")


# ---------------------------------------------------------------- small drawing helpers (all sizes in mm)
def T(x, y, s, fs=7, **k):
    k.setdefault("ha", "center"); k.setdefault("va", "center"); k.setdefault("color", INK)
    return ax.text(x, y, s, fontsize=fs, **k)


def rbox(x, y, w, h, fc, ec="none", lw=0.6, r=2.0, z=0, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, **k))


def arrow(x1, y1, x2, y2, c=INK, lw=0.9, ms=7, cs="arc3,rad=0", z=5):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c,
                                 connectionstyle=cs, zorder=z, shrinkA=0, shrinkB=0))


def panel(x, y, w, h, letter, title):
    rbox(x, y, w, h, PANEL, ec=LGREY, lw=0.5, r=2.5)
    T(x + 2.2, y + h - 3.2, letter, 9, weight="bold", ha="left")
    T(x + 6.0, y + h - 3.2, title, 8, weight="bold", ha="left")


def badge(x, y, n, text, w):
    """Dark tag naming which of the three problems this panel answers."""
    rbox(x, y, w, 4.6, INK, r=1.2, z=6)
    ax.add_patch(Circle((x + 2.6, y + 2.3), 1.65, fc="white", ec="none", zorder=7))
    T(x + 2.6, y + 2.28, str(n), 6.5, weight="bold", zorder=8)
    T(x + 5.0, y + 2.3, text, 6.3, color="white", ha="left", zorder=8)


def cylinder(x, y, w, h, fc, label):
    """Database drum, (x, y) = bottom-left."""
    e = w * 0.32
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=INK, lw=0.5, zorder=2))
    ax.add_patch(Rectangle((x + 0.25, y - 0.1), w - 0.5, h, fc=fc, ec="none", zorder=2.1))
    ax.add_patch(Ellipse((x + w / 2, y), w, e, fc=fc, ec=INK, lw=0.5, zorder=1.9))
    ax.add_patch(Ellipse((x + w / 2, y + h), w, e, fc="white", ec=INK, lw=0.5, zorder=3))
    for f in (0.35, 0.68):
        ax.add_patch(matplotlib.patches.Arc((x + w / 2, y + h * f), w, e, theta1=180, theta2=360, ec=INK, lw=0.35, zorder=3))
    T(x + w / 2, y - 2.6, label, 6.2)


def paper_stack(x, y, w=6.5, h=8.0):
    for i in range(3, -1, -1):
        dx = i * 0.9
        ax.add_patch(Rectangle((x + dx, y + dx), w, h, fc="white", ec=INK, lw=0.45, zorder=3 - i * 0.1))
    for j in range(4):
        ax.plot([x + 1.0, x + w - 1.0], [y + h - 2.0 - j * 1.4] * 2, color=GREY, lw=0.45, zorder=3.2)


def fly(cx, cy, s=1.0, z=4):
    """Simple top-view Drosophila: red eyes, striped abdomen, two wings, six legs."""
    for side in (-1, 1):                                                       # legs
        for k, (a, b) in enumerate([(1.6, 2.4), (0.4, 0.2), (-1.0, -2.2)]):
            ax.plot([cx + side * 0.9 * s, cx + side * 3.4 * s], [cy + a * s, cy + b * s + side * 0], color=INK, lw=0.5, zorder=z - 1)
    for side in (-1, 1):                                                       # wings
        ax.add_patch(Ellipse((cx + side * 2.0 * s, cy - 2.3 * s), 2.8 * s, 6.6 * s, angle=side * 22, fc="#DDEFF9", ec=BLUE,
                             lw=0.45, alpha=0.95, zorder=z + 0.5))
    ax.add_patch(Ellipse((cx, cy - 2.5 * s), 2.9 * s, 5.0 * s, fc="#E9C46A", ec=INK, lw=0.5, zorder=z))   # abdomen
    for k in range(3):
        ax.add_patch(Rectangle((cx - 1.3 * s, cy - (1.4 + k * 1.25) * s), 2.6 * s, 0.45 * s, fc="#6B4E16", ec="none", zorder=z + 0.1))
    ax.add_patch(Ellipse((cx, cy + 0.6 * s), 2.9 * s, 2.7 * s, fc="#C9A227", ec=INK, lw=0.5, zorder=z + 0.2))  # thorax
    ax.add_patch(Ellipse((cx, cy + 2.4 * s), 2.6 * s, 1.5 * s, fc="#C9A227", ec=INK, lw=0.5, zorder=z + 0.3))  # head
    for side in (-1, 1):
        ax.add_patch(Circle((cx + side * 1.05 * s, cy + 2.55 * s), 0.72 * s, fc=VERM, ec=INK, lw=0.35, zorder=z + 0.4))


def protein_blob(cx, cy, r, seed=3, fc=SKY, z=3):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 200)
    rr = r * (1 + 0.16 * np.sin(3 * t + rng.random() * 6) + 0.10 * np.sin(5 * t + rng.random() * 6) + 0.05 * np.sin(9 * t))
    ax.add_patch(Polygon(np.c_[cx + rr * np.cos(t), cy + rr * np.sin(t)], fc=fc, ec=BLUE, lw=0.5, zorder=z))
    # a ribbon-like backbone curl on top
    u = np.linspace(0, 1, 120)
    ax.plot(cx - 0.7 * r + 1.4 * r * u, cy + 0.35 * r * np.sin(u * 4 * np.pi) * (1 - 0.4 * u) - 0.1 * r, color=BLUE, lw=0.8, zorder=z + 0.1)


# ================================================================ layout: 2 rows x 3 panels
PW, PH, GX, GY = 54.0, 57.5, 4.0, 5.0
X = [2.0, 2.0 + PW + GX, 2.0 + 2 * (PW + GX)]
Y = [2.0 + PH + GY, 2.0]

# ---------------------------------------------------------------- a. Lifespan evidence -> labels   (problem 3)
x0, y0 = X[0], Y[0]
panel(x0, y0, PW, PH, "a", "Lifespan evidence")
cylinder(x0 + 3.0, y0 + 41.0, 7.0, 6.5, SKY, "GenAge")
cylinder(x0 + 14.5, y0 + 41.0, 7.0, 6.5, SKY, "SynergyAge")
cylinder(x0 + 26.0, y0 + 41.0, 7.0, 6.5, SKY, "FlyBase")
paper_stack(x0 + 37.5, y0 + 40.0)
T(x0 + 42.5, y0 + 38.4, "12 screens\nwith null results", 6.2, linespacing=1.0, va="top")
T(x0 + PW / 2, y0 + 32.4, "20,074 lifespan records, 2,298 genes", 6.3, style="italic", color="#444444")
# fly + survival curve
fly(x0 + 8.0, y0 + 21.0, s=1.25)
cx, cy, cw, ch = x0 + 17.5, y0 + 15.0, 13.0, 11.0
ax.plot([cx, cx, cx + cw], [cy + ch, cy, cy], color=INK, lw=0.6)
t = np.linspace(0, 1, 60)
ax.plot(cx + cw * t, cy + ch * (1 - t ** 4), color=BLUE, lw=1.0)
ax.plot(cx + cw * t * 0.78, cy + ch * (1 - t ** 4), color=GREY, lw=1.0, ls=(0, (2, 1)))
T(cx + cw / 2, cy - 2.0, "age", 6.2); T(cx - 1.6, cy + ch / 2, "alive", 6.2, rotation=90)
arrow(cx + cw + 1.2, cy + ch / 2, cx + cw + 4.6, cy + ch / 2, lw=0.7, ms=6)
# label tally: one row of dots per label, area-free (just keys + counts)
lx, ly = x0 + 36.0, y0 + 26.2
for i, (c, ec, n, lab) in enumerate([(BLUE, BLUE, "482", "strong +"), (SKY, BLUE, "1,209", "weaker +"),
                                     (VERM, VERM, "13", "tested \u2212"), ("white", GREY, "12,282", "unknown")]):
    yy = ly - i * 3.4
    ax.add_patch(Circle((lx, yy), 1.05, fc=c, ec=ec, lw=0.5, zorder=4))
    T(lx + 1.9, yy, n, 6.5, ha="left", weight="bold"); T(lx + 9.6, yy, lab, 6.2, ha="left")
T(lx + 7.5, ly + 3.6, "one label per gene", 6.2, style="italic", color="#444444")
badge(x0 + 2.0, y0 + 2.0, 3, "No negatives \u2192 positive-unlabelled learning", PW - 4.0)
arrow(x0 + 8.0, y0 + 30.6, x0 + 8.0, y0 + 27.4, lw=0.7, ms=6)

# ---------------------------------------------------------------- b. Seven feature groups
x0, y0 = X[1], Y[0]
panel(x0, y0, PW, PH, "b", "Seven public feature groups")
tiles = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (1, 2)]
tw, th = 15.6, 13.6
gx0, gy0 = x0 + 2.5, y0 + PH - 8.5          # top-left of grid
def tile_xy(c, r):
    return gx0 + c * (tw + 1.8), gy0 - (r + 1) * (th + 1.2)
names = ["Function tags", "Protein AI\n(ESM-2)", "Tissue\nexpression", "Location\nin cell", "Interaction\npartners",
         "Orthologues\n(H, M, W, Y)", "3D shape\n(AlphaFold)"]
for (c, r), nm in zip(tiles, names):
    tx, ty = tile_xy(c, r)
    rbox(tx, ty, tw, th, "white", ec=LGREY, lw=0.5, r=1.5, z=1)
    T(tx + tw / 2, ty + 2.6, nm, 5.9, linespacing=0.95, va="center")
# icons (centres at upper part of each tile)
def ic(c, r): tx, ty = tile_xy(c, r); return tx + tw / 2, ty + th - 4.3
# 1 function tags: two luggage tags
cx, cy = ic(0, 0)
for k, (dx, dy, col, s) in enumerate([(-2.0, 0.8, ORANGE, "GO"), (2.0, -0.8, YELLOW, "KW")]):
    px, py = cx + dx, cy + dy
    ax.add_patch(Polygon([[px - 3.2, py - 1.6], [px + 1.8, py - 1.6], [px + 3.2, py], [px + 1.8, py + 1.6], [px - 3.2, py + 1.6]],
                         fc=col, ec=INK, lw=0.45, zorder=3 + k))
    ax.add_patch(Circle((px + 1.9, py), 0.35, fc="white", ec=INK, lw=0.3, zorder=3.2 + k))
    T(px - 0.9, py, s, 5.6, weight="bold", zorder=3.3 + k)
# 2 protein AI: bead chain -> vector of numbers
cx, cy = ic(1, 0)
cols = [ORANGE, SKY, GREEN, YELLOW, BLUE, PURPLE]
for k in range(6):
    ax.add_patch(Circle((cx - 5.6 + k * 1.45, cy + 1.2 + 0.7 * np.sin(k * 1.3)), 0.7, fc=cols[k], ec=INK, lw=0.3, zorder=3))
ax.plot([cx - 5.6 + k * 1.45 for k in range(6)], [cy + 1.2 + 0.7 * np.sin(k * 1.3) for k in range(6)], color=INK, lw=0.4, zorder=2.9)
arrow(cx + 2.8, cy + 1.2, cx + 4.3, cy + 1.2, lw=0.5, ms=4)
for k, v in enumerate([0.6, 0.2, 0.9, 0.4, 0.75]):
    ax.add_patch(Rectangle((cx + 4.7, cy + 3.1 - k * 0.95), 1.4 * v + 0.4, 0.75, fc=BLUE, ec="none", zorder=3))
# 3 tissue expression: fly-body outline with coloured tissue spots (heat strip)
cx, cy = ic(2, 0)
for k, v in enumerate([0.15, 0.8, 0.45, 1.0, 0.3, 0.6]):
    ax.add_patch(Rectangle((cx - 5.4 + k * 1.8, cy - 1.5), 1.6, 1.0 + 3.6 * v, fc=matplotlib.cm.viridis(0.15 + 0.8 * v), ec="none", zorder=3))
ax.plot([cx - 5.8, cx + 5.6], [cy - 1.55, cy - 1.55], color=INK, lw=0.5)
# 4 location: cell with nucleus and a protein dot at the membrane
cx, cy = ic(0, 1)
ax.add_patch(Ellipse((cx, cy), 11.0, 7.6, fc="#EAF4EC", ec=GREEN, lw=0.7, zorder=3))
ax.add_patch(Circle((cx - 1.2, cy - 0.2), 2.0, fc="#BFDCC6", ec=GREEN, lw=0.5, zorder=3.1))
ax.add_patch(Circle((cx + 4.6, cy + 1.3), 0.75, fc=VERM, ec=INK, lw=0.3, zorder=3.2))
ax.add_patch(Circle((cx + 1.8, cy - 2.2), 0.55, fc=VERM, ec=INK, lw=0.3, zorder=3.2))
# 5 interaction partners: small network
cx, cy = ic(1, 1)
P = np.array([[0, 0], [-4.2, 2.0], [-3.5, -2.3], [3.8, 2.4], [4.4, -1.6], [0.6, 3.6], [-0.4, -3.4]])
for a, b in [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (3, 5), (1, 2), (4, 6)]:
    ax.plot([cx + P[a, 0], cx + P[b, 0]], [cy + P[a, 1], cy + P[b, 1]], color=GREY, lw=0.5, zorder=2.9)
for i, (px, py) in enumerate(P):
    ax.add_patch(Circle((cx + px, cy + py), 1.05 if i == 0 else 0.75, fc=BLUE if i == 0 else SKY, ec=INK, lw=0.3, zorder=3))
# 6 orthologues: tree to fly + 4 species letters
cx, cy = ic(2, 1)
leaves = ["fly", "H", "M", "W", "Y"]
for k, lab in enumerate(leaves):
    lx_ = cx - 5.2 + k * 2.6
    ax.plot([lx_, lx_], [cy - 0.2, cy + 1.6], color=INK, lw=0.5)
    lab = "F" if lab == "fly" else lab
    ax.add_patch(Circle((lx_, cy - 1.4), 1.05, fc={"F": BLUE, "H": PURPLE, "M": PURPLE}.get(lab, ORANGE), ec="none", zorder=3))
    T(lx_, cy - 1.42, lab, 5.4, color="white", weight="bold", zorder=4)
ax.plot([cx - 5.2, cx + 5.2], [cy + 1.6, cy + 1.6], color=INK, lw=0.5)
ax.plot([cx, cx], [cy + 1.6, cy + 3.4], color=INK, lw=0.5)
# 7 3D shape: protein blob in a cube (dashed tile = tested separately)
cx, cy = ic(1, 2)
s = 4.0
ax.add_patch(Rectangle((cx - s, cy - s + 0.6), 2 * s - 1.0, 2 * s - 1.0, fc="none", ec=GREY, lw=0.5, zorder=3.3))
ax.add_patch(Polygon([[cx - s, cy + s - 0.4], [cx - s + 1.6, cy + s + 0.8], [cx + s + 0.6, cy + s + 0.8], [cx + s - 1.0, cy + s - 0.4]],
                     fc="none", ec=GREY, lw=0.5, zorder=3.3))
ax.plot([cx + s - 1.0, cx + s + 0.6, cx + s + 0.6], [cy - s + 0.6, cy - s + 1.8, cy + s + 0.8], color=GREY, lw=0.5, zorder=3.3)
protein_blob(cx - 0.2, cy + 0.9, 2.6, seed=5)
tx, ty = tile_xy(1, 2)
rbox(tx, ty, tw, th, "none", ec=GREY, lw=0.6, r=1.5, z=1.5, ls=(0, (2, 1.2)))
T(tx - 1.0, ty + th / 2 + 1.0, "used in the\nmain models", 5.9, ha="right", color="#444444", linespacing=0.95)
T(tx + tw + 1.0, ty + th / 2 + 1.0, "tested\nseparately (e)", 5.9, ha="left", color="#444444", linespacing=0.95)
T(x0 + PW / 2, y0 + 3.3, "2,691 numbers for each of 13,986 genes", 6.3, style="italic", color="#444444")

# ---------------------------------------------------------------- c. Fair test: leakage removed + family split   (problem 1)
x0, y0 = X[2], Y[0]
panel(x0, y0, PW, PH, "c", "A fair test")
# leak 1: GO tag crossed out
px, py = x0 + 3.5, y0 + 43.0
ax.add_patch(Polygon([[px, py], [px + 18.5, py], [px + 21.0, py + 2.4], [px + 18.5, py + 4.8], [px, py + 4.8]],
                     fc=ORANGE, ec=INK, lw=0.45, zorder=3))
T(px + 9.5, py + 2.4, "GO: adult lifespan", 5.8, zorder=4)
ax.plot([px - 0.5, px + 21.5], [py - 0.4, py + 5.2], color=VERM, lw=1.3, zorder=5)
# leak 2: lifespan papers crossed out
paper_stack(x0 + 31.0, y0 + 41.5, w=6.0, h=7.0)
ax.plot([x0 + 29.8, x0 + 40.8], [y0 + 40.5, y0 + 51.3], color=VERM, lw=1.3, zorder=5)
ax.plot([x0 + 29.8, x0 + 40.8], [y0 + 51.3, y0 + 40.5], color=VERM, lw=1.3, zorder=5)
T(x0 + 47.6, y0 + 45.5, "notes\nciting\n1,173\nlifespan\npapers", 5.6, linespacing=0.92)
T(x0 + PW / 2, py - 4.3, "label-leaking inputs removed", 6.2, style="italic", color="#444444")
# family split: 5 folds, families kept together
fx, fy, fw, fh = x0 + 4.0, y0 + 10.6, 8.2, 19.6
fam_cols = [BLUE, ORANGE, GREEN, PURPLE, SKY, YELLOW, VERM, GREY]
layout = [[0, 0, 0, 5, 5], [1, 1, 6, 6, 6], [2, 2, 2, 2], [3, 3, 7, 7, 7], [4, 4, 4, 0]]
layout[4] = [4, 4, 4]                          # every family sits in one fold only
for f in range(5):
    xx = fx + f * (fw + 1.2)
    rbox(xx, fy, fw, fh, "white", ec=INK if f == 2 else LGREY, lw=0.9 if f == 2 else 0.5, r=1.0, z=2)
    T(xx + fw / 2, fy - 1.9, f"fold {f + 1}", 5.8)
    for k, fam in enumerate(layout[f]):
        ax.add_patch(Circle((xx + fw / 2 + (-1.5 if k % 2 == 0 else 1.5), fy + fh - 3.0 - k * 3.6), 1.15,
                            fc=fam_cols[fam], ec=INK, lw=0.3, zorder=3))
layout_ok = True
T(fx + 2 * (fw + 1.2) + fw / 2, fy + fh + 1.5, "test fold", 5.8, weight="bold")
T(x0 + PW / 2, y0 + 34.9, "6,495 gene families kept whole, nested tuning", 6.2, style="italic", color="#444444")
badge(x0 + 2.0, y0 + 2.0, 1, "Label leakage \u2192 clean inputs + family split", PW - 4.0)

# ---------------------------------------------------------------- d. Models vs paper count   (problem 2)
x0, y0 = X[0], Y[1]
panel(x0, y0, PW, PH, "d", "Tuned models vs paper count")
# model icons: decision tree + small network
cx, cy = x0 + 9.5, y0 + 44.5
nodes = [(0, 3.2), (-2.8, 0.6), (2.8, 0.6), (-4.0, -2.0), (-1.6, -2.0), (1.6, -2.0), (4.0, -2.0)]
for a, b in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
    ax.plot([cx + nodes[a][0], cx + nodes[b][0]], [cy + nodes[a][1], cy + nodes[b][1]], color=INK, lw=0.5)
for i, (nx, ny) in enumerate(nodes):
    ax.add_patch(Circle((cx + nx, cy + ny), 0.85, fc=GREEN if i > 2 else "white", ec=INK, lw=0.4, zorder=3))
cx = x0 + 23.0
layers = [[-2.4, 0, 2.4], [-3.4, -1.1, 1.1, 3.4], [0]]
for li in range(2):
    for a in layers[li]:
        for b in layers[li + 1]:
            ax.plot([cx - 3.5 + li * 3.5, cx + li * 3.5], [cy + a * 0.9, cy + b * 0.9], color=GREY, lw=0.35, zorder=2)
for li, L in enumerate(layers):
    for a in L:
        ax.add_patch(Circle((cx - 3.5 + li * 3.5, cy + a * 0.9), 0.8, fc=SKY if li < 2 else BLUE, ec=INK, lw=0.35, zorder=3))
T(x0 + 16.0, y0 + 38.6, "tuned machine-learning models", 6.2)
# vs: book stack = paper count
T(x0 + 32.5, y0 + 44.5, "vs", 7.5, weight="bold", style="italic")
for k in range(4):
    ax.add_patch(Rectangle((x0 + 39.0 + (k % 2) * 0.6, y0 + 40.6 + k * 2.0), 10.0, 1.8, fc=[VERM, ORANGE, YELLOW, GREY][k],
                           ec=INK, lw=0.4, zorder=3))
T(x0 + 44.6, y0 + 38.6, "paper count", 6.2)
# mini bar chart of average precision (Table 3)
bx, by, bh = x0 + 6.0, y0 + 11.0, 16.5
vals = [("chance", 0.034, "white", GREY), ("papers", 0.139, GREY, INK), ("XGBoost", 0.185, SKY, INK),
        ("ensemble", 0.201, BLUE, INK)]
sc = bh / 0.22
ax.plot([bx - 1.0, bx + 43.0], [by, by], color=INK, lw=0.6)
for i, (lab, v, fc, ec) in enumerate(vals):
    xx = bx + 1.0 + i * 10.5
    ax.add_patch(Rectangle((xx, by), 7.0, v * sc, fc=fc, ec=ec, lw=0.5, zorder=3, hatch="////" if lab == "papers" else None))
    T(xx + 3.5, by + v * sc + 1.4, f"{v:.3f}", 6.0, weight="bold")
    T(xx + 3.5, by - 2.0, lab, 5.9)
T(bx - 3.0, by + bh / 2, "avg. precision", 5.9, rotation=90)
T(x0 + PW / 2, y0 + 33.4, "models also win within all 5 bands of study intensity", 6.0,
  style="italic", color="#444444")
badge(x0 + 2.0, y0 + 2.0, 2, "Study bias \u2192 compare with paper count", PW - 4.0)

# ---------------------------------------------------------------- e. 3D structure test
x0, y0 = X[1], Y[1]
panel(x0, y0, PW, PH, "e", "Does 3D shape add anything?")
# protein in cube -> depth map image -> CNN
cx, cy = x0 + 9.5, y0 + 40.5
s = 6.0
ax.add_patch(Rectangle((cx - s, cy - s), 2 * s, 2 * s, fc="none", ec=INK, lw=0.5, zorder=4))
ax.add_patch(Polygon([[cx - s, cy + s], [cx - s + 2.4, cy + s + 2.0], [cx + s + 2.4, cy + s + 2.0], [cx + s, cy + s]],
                     fc="none", ec=INK, lw=0.5, zorder=4))
ax.plot([cx + s, cx + s + 2.4, cx + s + 2.4], [cy - s, cy - s + 2.0, cy + s + 2.0], color=INK, lw=0.5, zorder=4)
protein_blob(cx + 0.4, cy + 0.6, 4.2, seed=3)
T(cx + 1.0, cy - s - 2.6, "AlphaFold protein\nin a cube", 6.0, linespacing=0.95, va="top")
arrow(cx + s + 3.6, cy, cx + s + 7.0, cy, lw=0.7, ms=6)
# depth map: synthetic illustration
n = 64
yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
rng = np.random.default_rng(1)
th_ = np.arctan2(yy, xx)
rad = 0.78 * (1 + 0.15 * np.sin(3 * th_ + 0.7) + 0.08 * np.sin(5 * th_ + 2))
d = np.sqrt(xx ** 2 + yy ** 2)
img = np.where(d < rad, np.sqrt(np.clip(1 - (d / rad) ** 2, 0, 1)) + 0.10 * np.sin(6 * xx) * np.cos(5 * yy), np.nan)
for k, off in enumerate([(1.8, -1.8), (0.9, -0.9), (0, 0)]):
    ix, iy = cx + s + 8.2 + off[0], cy - 5.8 + off[1] + 0.5
    if k < 2:
        ax.add_patch(Rectangle((ix, iy), 11.6, 11.6, fc="#EEEEEE", ec=INK, lw=0.4, zorder=4 + k))
    else:
        ax.add_patch(Rectangle((ix, iy), 11.6, 11.6, fc="#EEEEEE", ec=INK, lw=0.4, zorder=6))
        ax.imshow(img, extent=(ix, ix + 11.6, iy, iy + 11.6), cmap="viridis", origin="lower", zorder=6.5, interpolation="bilinear")
ax.set_xlim(0, W); ax.set_ylim(0, H)
T(cx + s + 15.0, cy - s - 2.6, "6 depth maps\n(513 \u00d7 513)", 6.0, linespacing=0.95, va="top")
arrow(cx + s + 22.8, cy, cx + s + 26.0, cy, lw=0.7, ms=6)
# CNN: stacked shrinking slabs
for k, (hh, ww) in enumerate([(9.0, 1.6), (6.6, 1.6), (4.2, 1.6)]):
    ax.add_patch(Rectangle((cx + s + 26.8 + k * 2.6, cy - hh / 2), ww, hh, fc=[SKY, BLUE, PURPLE][k], ec=INK, lw=0.4, zorder=4))
T(cx + s + 30.0, cy - s - 2.6, "ResNet", 6.0, va="top")
# result
rx, ry = x0 + 4.0, y0 + 9.0
T(x0 + PW / 2, y0 + 25.6, "result (average precision, XGBoost)", 6.2, style="italic", color="#444444")
for i, (lab, v, fc) in enumerate([("without shape", 0.1795, SKY), ("with shape", 0.1803, BLUE)]):
    yy_ = ry + 10.6 - i * 5.0
    T(rx + 15.0, yy_, lab, 6.2, ha="right")
    ax.add_patch(Rectangle((rx + 16.5, yy_ - 1.6), v * 140, 3.2, fc=fc, ec=INK, lw=0.4, zorder=3))
    T(rx + 17.5 + v * 140, yy_, f"{v:.3f}", 6.2, ha="left", weight="bold")
T(x0 + PW / 2, y0 + 5.6, "shape learns enzymes (ROC AUC 0.77)\nbut adds nothing for lifespan", 6.2,
  linespacing=1.0, weight="bold", color=INK)

# ---------------------------------------------------------------- f. Shortlist of 20
x0, y0 = X[2], Y[1]
panel(x0, y0, PW, PH, "f", "Shortlist for fly experiments")
genes = ["Traf6", "egr", "Tak1", "Sik3"]
lx, ly = x0 + 4.0, y0 + 44.0
for i, g in enumerate(genes):
    yy_ = ly - i * 4.3
    rbox(lx, yy_ - 1.7, 26.0, 3.4, "white", ec=LGREY, lw=0.4, r=0.8, z=2)
    T(lx + 1.6, yy_, f"{i + 1}", 6.2, weight="bold", ha="left")
    T(lx + 4.8, yy_, g, 6.4, style="italic", ha="left")
    ax.add_patch(Rectangle((lx + 14.0, yy_ - 0.8), 11.0 * (1 - 0.06 * i), 1.6, fc=BLUE, ec="none", zorder=3))
for k in range(3):
    ax.add_patch(Circle((lx + 13.0, ly - 4 * 4.3 + 1.0 - k * 0.9), 0.28, fc=INK, ec="none"))
yy_ = ly - 4 * 4.3 - 3.0
rbox(lx, yy_ - 1.7, 26.0, 3.4, "white", ec=LGREY, lw=0.4, r=0.8, z=2)
T(lx + 1.6, yy_, "20", 6.2, weight="bold", ha="left"); T(lx + 4.8, yy_, "untested genes", 6.2, ha="left")
T(lx + 13.0, ly + 3.4, "ranked untested genes", 6.0, style="italic", color="#444444")
arrow(lx + 27.5, ly - 8.0, lx + 31.5, ly - 8.0, lw=0.7, ms=6)
# fly vial with flies
vx, vy = x0 + 37.5, y0 + 25.0
ax.add_patch(Rectangle((vx, vy), 11.0, 21.0, fc="#F3F8FC", ec=INK, lw=0.6, zorder=2))
ax.add_patch(Rectangle((vx, vy), 11.0, 5.0, fc="#E9D8A6", ec=INK, lw=0.5, zorder=2.2))          # food
ax.add_patch(Rectangle((vx - 0.4, vy + 19.5), 11.8, 3.2, fc="#F5F5F5", ec=INK, lw=0.5, zorder=2.3))  # plug
for (fx_, fy_) in [(vx + 3.2, vy + 15.0), (vx + 7.6, vy + 11.0), (vx + 4.2, vy + 8.6)]:
    fly(fx_, fy_, s=0.5, z=3)
T(vx + 5.5, vy - 2.4, "lifespan\nassay", 6.0, linespacing=0.95, va="top")
T(x0 + PW / 2, y0 + 12.2, "each with a confidence value,\nhuman orthologue and fly stocks", 6.2,
  linespacing=1.05, color=INK)
T(x0 + PW / 2, y0 + 5.0, "chosen among less-studied genes\n(bands 3\u20135)", 6.0, linespacing=1.0, style="italic", color="#444444")

# ---------------------------------------------------------------- flow arrows between panels
c_ = "#555555"
for i in range(2):
    arrow(X[i] + PW + 0.4, Y[0] + PH / 2 + 6, X[i + 1] - 0.4, Y[0] + PH / 2 + 6, c=c_, lw=1.4, ms=9)
    arrow(X[i] + PW + 0.4, Y[1] + PH / 2 + 6, X[i + 1] - 0.4, Y[1] + PH / 2 + 6, c=c_, lw=1.4, ms=9)
# c -> d: down and back to the left, in the gap between rows
yg = Y[0] - GY / 2
ax.plot([X[2] + PW / 2, X[2] + PW / 2], [Y[0] - 0.4, yg], color=c_, lw=1.4, zorder=5, solid_capstyle="butt")
ax.plot([X[2] + PW / 2, X[0] + PW / 2], [yg, yg], color=c_, lw=1.4, zorder=5)
arrow(X[0] + PW / 2, yg + 0.05, X[0] + PW / 2, Y[1] + PH + 0.4, c=c_, lw=1.4, ms=9)


# ---------------------------------------------------------------- save
def save(fig, name, dpi):
    fig.savefig(OUT / f"{name}.pdf")
    png = OUT / f"{name}_tmp.png"
    fig.savefig(png, dpi=dpi)
    im = Image.open(png).convert("RGB")
    im.save(OUT / f"{name}.tif", compression="tiff_lzw", dpi=(dpi, dpi))
    im.resize((int(im.width * 600 / dpi), int(im.height * 600 / dpi)), Image.LANCZOS).save(OUT / f"{name}_preview_600dpi.png", dpi=(600, 600))
    png.unlink(); plt.close(fig)
    print("saved", OUT / name, im.size, f"{dpi} dpi")


save(fig, "Fig1", 1200)
