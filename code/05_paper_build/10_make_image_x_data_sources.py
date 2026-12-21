"""Image x: the public data sources, one tile each, with a drawn picture of what it gives us,
all flowing into one row per fly gene. Icons are our own drawings (no organisation logos).
Same rules as Fig. 1: 174 mm wide, Arial 6-9 pt, Okabe-Ito colour-blind-safe colours, no title inside.
Writes publication/images/Fig2.tif (1200 dpi, RGB, LZW), Fig2.pdf (vector), Fig2_preview_600dpi.png (Fig. 2, data sources; was image_x until 3 Dec 2026).
Numbers typed in from publication/tables (Table1_lifespan_sources.csv, Table2_feature_groups.csv, label_counts.csv).
Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/10_make_image_x_data_sources.py"
"""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Circle, Rectangle, Polygon, Arc
from PIL import Image

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else Path(r"F:\Fly Longevity Gene Prediction")
OUT = (Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "publication") / "images"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 7, "pdf.fonttype": 42})
ORANGE, SKY, BLUE, VERM, GREEN, YELLOW, PURPLE = "#E69F00", "#56B4E9", "#0072B2", "#D55E00", "#009E73", "#F0E442", "#CC79A7"
INK, GREY, LGREY, PANEL = "#222222", "#8C8C8C", "#D9D9D9", "#F7F7F7"

# the seven kinds of information each gene ends up with (colour = what a source gives)
GIVES = {"labels": ("lifespan label", ORANGE), "tags": ("function tags", YELLOW), "ai": ("protein AI", BLUE), "loc": ("location", "#BBBBBB"),
         "partners": ("partners", GREEN), "expr": ("expression", SKY), "orth": ("orthologues", PURPLE),
         "shape": ("3D shape", VERM)}

W, H = 174, 150
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")


def T(x, y, s, fs=7, **k):
    k.setdefault("ha", "center"); k.setdefault("va", "center"); k.setdefault("color", INK)
    return ax.text(x, y, s, fontsize=fs, **k)


def rbox(x, y, w, h, fc, ec="none", lw=0.6, r=2.0, z=0, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, **k))


def arrow(x1, y1, x2, y2, c=INK, lw=0.8, ms=6, z=5):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, zorder=z,
                                 shrinkA=0, shrinkB=0))


def fly(cx, cy, s=1.0, z=4):
    for side in (-1, 1):
        for a, b in [(1.6, 2.4), (0.4, 0.2), (-1.0, -2.2)]:
            ax.plot([cx + side * 0.9 * s, cx + side * 3.4 * s], [cy + a * s, cy + b * s], color=INK, lw=0.5, zorder=z - 1)
    for side in (-1, 1):
        ax.add_patch(Ellipse((cx + side * 2.0 * s, cy - 2.3 * s), 2.8 * s, 6.6 * s, angle=side * 22, fc="#DDEFF9", ec=BLUE,
                             lw=0.45, zorder=z + 0.5))
    ax.add_patch(Ellipse((cx, cy - 2.5 * s), 2.9 * s, 5.0 * s, fc="#E9C46A", ec=INK, lw=0.5, zorder=z))
    for k in range(3):
        ax.add_patch(Rectangle((cx - 1.3 * s, cy - (1.4 + k * 1.25) * s), 2.6 * s, 0.45 * s, fc="#6B4E16", ec="none", zorder=z + 0.1))
    ax.add_patch(Ellipse((cx, cy + 0.6 * s), 2.9 * s, 2.7 * s, fc="#C9A227", ec=INK, lw=0.5, zorder=z + 0.2))
    ax.add_patch(Ellipse((cx, cy + 2.4 * s), 2.6 * s, 1.5 * s, fc="#C9A227", ec=INK, lw=0.5, zorder=z + 0.3))
    for side in (-1, 1):
        ax.add_patch(Circle((cx + side * 1.05 * s, cy + 2.55 * s), 0.72 * s, fc=VERM, ec=INK, lw=0.35, zorder=z + 0.4))


def cylinder(x, y, w, h, fc=SKY):
    e = w * 0.32
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=INK, lw=0.5, zorder=2))
    ax.add_patch(Ellipse((x + w / 2, y), w, e, fc=fc, ec=INK, lw=0.5, zorder=1.9))
    ax.add_patch(Rectangle((x + 0.25, y - 0.1), w - 0.5, h, fc=fc, ec="none", zorder=2.1))
    ax.add_patch(Ellipse((x + w / 2, y + h), w, e, fc="white", ec=INK, lw=0.5, zorder=3))
    for f in (0.35, 0.68):
        ax.add_patch(Arc((x + w / 2, y + h * f), w, e, theta1=180, theta2=360, ec=INK, lw=0.35, zorder=3))


def tag(px, py, text, col, w=None, fs=5.6):
    w = w or 1.05 * len(text) + 2.2
    ax.add_patch(Polygon([[px, py - 1.3], [px + w, py - 1.3], [px + w + 1.2, py], [px + w, py + 1.3], [px, py + 1.3]],
                         fc=col, ec=INK, lw=0.4, zorder=3))
    T(px + w / 2 + 0.2, py, text, fs, zorder=4)


def network(cx, cy, sc=1.0, hub=GREEN, leaf="#A8DCC9", seed=0):
    P = np.array([[0, 0], [-4.2, 2.0], [-3.5, -2.3], [3.8, 2.4], [4.4, -1.6], [0.6, 3.6], [-0.4, -3.4], [6.6, 0.6], [-6.4, -0.2]]) * sc
    E = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (3, 5), (1, 2), (4, 6), (3, 7), (4, 7), (1, 8), (2, 8)]
    for a, b in E:
        ax.plot([cx + P[a, 0], cx + P[b, 0]], [cy + P[a, 1], cy + P[b, 1]], color=GREY, lw=0.4 + 1.2 * (a == 0 and b in (1, 3, 4)), zorder=2.9)
    for i, (px, py) in enumerate(P):
        ax.add_patch(Circle((cx + px, cy + py), (1.2 if i == 0 else 0.8) * sc, fc=hub if i == 0 else leaf, ec=INK, lw=0.3, zorder=3))


# ---------------------------------------------------------------- tile grid
TW, TH, GX, GY = 55.0, 37.0, 2.5, 2.5
X0, Ytop = 2.0, H - 2.0
def tile(col, row, name, version, gives):
    x, y = X0 + col * (TW + GX), Ytop - (row + 1) * TH - row * GY
    rbox(x, y, TW, TH, PANEL, ec=LGREY, lw=0.5, r=2.2)
    T(x + 2.5, y + TH - 3.3, name, 7.6, weight="bold", ha="left")
    T(x + 2.5, y + TH - 6.6, version, 6.0, ha="left", color="#555555")
    # bottom: coloured chips naming what this source gives each gene
    cx = x + 2.5
    for g in gives:
        lab, c = GIVES[g]
        w = 1.12 * len(lab) + 2.6
        rbox(cx, y + 1.8, w, 3.6, c, ec=INK if c in (YELLOW,) else "none", lw=0.3, r=1.0, z=3)
        T(cx + w / 2, y + 3.6, lab, 5.7, color="white" if c in (BLUE, GREEN, PURPLE, VERM) else INK, zorder=4)
        cx += w + 1.2
    return x, y

# 1 FlyBase -------------------------------------------------------
x, y = tile(0, 0, "FlyBase", "release FB2026_03", ["labels", "tags", "partners"])
fly(x + 10.0, y + 17.2, s=1.15)
# gene list card
cx0, cy0 = x + 19.0, y + 9.0
rbox(cx0, cy0, 13.0, 16.0, "white", ec=INK, lw=0.45, r=0.8, z=2)
for i, g in enumerate(["Sod1", "InR", "chico", "Thor", "foxo", "..."]):
    T(cx0 + 1.2, cy0 + 14.0 - i * 2.4, g, 5.4, ha="left", style="italic" if g != "..." else "normal", zorder=3)
T(cx0 + 6.5, cy0 - 1.6, "~14,000 genes", 5.5, color="#444444")
# phenotype + GO + families
tag(x + 35.0, y + 25.0, "GO: DNA repair", YELLOW, fs=5.2)
tag(x + 33.5, y + 21.3, "phenotype: short-lived", "#F6D7A7", w=17.5, fs=5.0)
network(x + 41.0, y + 13.6, sc=0.55)
# paralogue family: three siblings under one parent
fx, fy = x + 49.5, y + 12.0
ax.plot([fx, fx], [fy + 2.8, fy + 4.2], color=INK, lw=0.45); ax.plot([fx - 2.2, fx + 2.2], [fy + 2.8, fy + 2.8], color=INK, lw=0.45)
for d in (-2.2, 0, 2.2):
    ax.plot([fx + d, fx + d], [fy + 2.8, fy + 1.6], color=INK, lw=0.45)
    ax.add_patch(Circle((fx + d, fy + 0.9), 0.7, fc=ORANGE, ec=INK, lw=0.3, zorder=3))
T(fx, fy - 1.0, "families", 5.4)
T(x + 41.0, y + 9.0, "partners", 5.4)

# 2 GenAge + SynergyAge ------------------------------------------
x, y = tile(1, 0, "GenAge and SynergyAge", "GenAge Build 21; SynergyAge (2020)", ["labels"])
cylinder(x + 4.0, y + 15.0, 7.5, 7.5); cylinder(x + 4.0, y + 15.0 - 0.0, 7.5, 0.0)
T(x + 7.75, y + 11.0, "curated\nexperiments", 5.5, linespacing=0.95)
gx, gy, gw, gh = x + 19.0, y + 10.0, 24.0, 15.5
ax.plot([gx, gx, gx + gw], [gy + gh, gy, gy], color=INK, lw=0.6)
t = np.linspace(0, 1, 80)
ax.plot(gx + gw * t, gy + gh * (1 - t ** 4), color=BLUE, lw=1.1)
ax.plot(gx + gw * t * 0.72, gy + gh * (1 - t ** 4), color=GREY, lw=1.1, ls=(0, (2, 1)))
T(gx + gw * 0.50, gy + gh * 0.32, "normal", 5.5, color="#555555", ha="right")
T(gx + gw + 0.6, gy + 2.5, "gene\nchanged:\nlives\nlonger", 5.2, color=BLUE, linespacing=0.95, ha="left")
T(gx + gw / 2, gy - 1.6, "age (days)", 5.5); T(gx - 1.6, gy + gh / 2, "% alive", 5.5, rotation=90)

# 3 Published screens ---------------------------------------------
x, y = tile(2, 0, "Published lifespan screens", "11 papers + 1 PhD thesis, read by hand", ["labels"])
for i in range(3, -1, -1):
    d = i * 1.0
    ax.add_patch(Rectangle((x + 4.0 + d, y + 9.5 + d), 10.0, 13.0, fc="white", ec=INK, lw=0.45, zorder=3 - i * 0.1))
for j in range(6):
    ax.plot([x + 5.5, x + 12.5], [y + 20.5 - j * 1.6] * 2, color=GREY, lw=0.45, zorder=3.2)
arrow(x + 19.0, y + 16.5, x + 22.5, y + 16.5)
# results table: gene | effect
rx, ry = x + 24.0, y + 9.0
rows = [("gene", "effect", None), ("gene A", "longer", BLUE), ("gene B", "shorter", ORANGE), ("gene C", "no effect", GREY),
        ("gene D", "no effect", GREY)]
for i, (g, e, c) in enumerate(rows):
    yy = ry + 16.5 - i * 3.4
    rbox(rx, yy - 1.5, 28.0, 3.0, "white" if i else "#EDEDED", ec=LGREY, lw=0.4, r=0.5, z=2)
    T(rx + 1.2, yy, g, 5.5, ha="left", weight="normal" if i else "bold")
    if c:
        ax.add_patch(Circle((rx + 16.0, yy), 0.75, fc=c, ec="none", zorder=3))
    T(rx + 17.4 if c else rx + 15.2, yy, e, 5.5, ha="left", weight="normal" if i else "bold")
T(rx + 14.0, ry - 1.5, "keeps the genes with no effect", 5.4, style="italic", color="#444444")

# 4 UniProt -----------------------------------------------------
x, y = tile(0, 1, "UniProt", "protein sequences and keywords", ["tags", "loc", "ai"])
seq = "MVVKAVCVINGDAKGTVFFEQESSGTPVKVSGEVCGLAKGLHGFHVHEFGDNTNGCMSSG"
cols = {"A": SKY, "V": SKY, "L": SKY, "I": SKY, "M": SKY, "F": SKY, "K": BLUE, "R": BLUE, "D": VERM, "E": VERM,
        "G": "#DDDDDD", "S": YELLOW, "T": YELLOW, "N": YELLOW, "Q": YELLOW, "C": ORANGE, "H": PURPLE, "P": "#DDDDDD", "Y": GREEN, "W": GREEN}
for i, a in enumerate(seq[:40]):
    r_, c_ = divmod(i, 20)
    xx, yy = x + 3.5 + c_ * 2.45, y + 22.5 - r_ * 3.0
    ax.add_patch(Rectangle((xx - 1.1, yy - 1.3), 2.2, 2.6, fc=cols.get(a, "white"), ec="white", lw=0.3, zorder=3))
    T(xx, yy, a, 5.0, zorder=4, family="monospace" if False else None)
T(x + 27.0, y + 17.0, "amino-acid sequence (one letter per amino acid)", 5.3, style="italic", color="#444444")
tag(x + 3.5, y + 11.2, "antioxidant", YELLOW, fs=5.3)
tag(x + 19.0, y + 11.2, "metal-binding", YELLOW, fs=5.3)
tag(x + 36.0, y + 11.2, "cytoplasm", YELLOW, fs=5.3)

# 5 ESM-2 -------------------------------------------------------
x, y = tile(1, 1, "ESM-2 protein language model", "650M version, run on our GPU", ["ai"])
for i, a in enumerate("MVVKAVCV"):
    xx, yy = x + 4.0, y + 25.0 - i * 2.2
    ax.add_patch(Rectangle((xx - 1.0, yy - 1.0), 2.0, 2.0, fc=cols.get(a, "white"), ec="white", lw=0.3, zorder=3))
    T(xx, yy, a, 4.9, zorder=4)
T(x + 5.5, y + 7.4, "sequence", 5.4)
arrow(x + 6.5, y + 17.0, x + 9.5, y + 17.0)
# network layers
layers = [6, 7, 7, 6]
for li in range(len(layers)):
    n = layers[li]
    ys = np.linspace(-1, 1, n) * 6.4
    if li < len(layers) - 1:
        ys2 = np.linspace(-1, 1, layers[li + 1]) * 6.4
        for a in ys:
            for b in ys2:
                ax.plot([x + 12.0 + li * 6.0, x + 18.0 + li * 6.0], [y + 17 + a, y + 17 + b], color=LGREY, lw=0.3, zorder=2)
    for a in ys:
        ax.add_patch(Circle((x + 12.0 + li * 6.0, y + 17 + a), 0.75, fc=SKY if li < 3 else BLUE, ec=INK, lw=0.3, zorder=3))
T(x + 21.0, y + 8.0, "33 layers,\n650 million weights", 5.3, linespacing=0.95)
arrow(x + 31.0, y + 17.0, x + 34.0, y + 17.0)
rng = np.random.default_rng(4)
for k in range(12):
    v = rng.uniform(-1, 1)
    ax.add_patch(Rectangle((x + 36.0, y + 25.6 - k * 1.45), 0.2, 1.1, fc=INK, ec="none", zorder=3))
    ax.add_patch(Rectangle((x + 41.0, y + 25.6 - k * 1.45), 6.0 * v, 1.1, fc=BLUE if v > 0 else VERM, ec="none", zorder=3))
    T(x + 36.0 + 9.5 if False else x + 49.0, y + 26.15 - k * 1.45, "", 4)
ax.plot([x + 41.0, x + 41.0], [y + 8.6, y + 27.0], color=INK, lw=0.4)
T(x + 41.0, y + 7.4, "1,280 numbers", 5.6, weight="bold")

# 6 STRING ------------------------------------------------------
x, y = tile(2, 1, "STRING", "version 12, predicted partners", ["partners"])
network(x + 22.0, y + 17.0, sc=1.5)
T(x + 22.0, y + 17.5, "", 5)
T(x + 45.0, y + 24.0, "thick = strong\nevidence", 5.4, linespacing=0.95, color="#444444")
T(x + 45.0, y + 12.5, "text-mining\nlinks left out", 5.4, linespacing=0.95, color=VERM)

# 7 Expression --------------------------------------------------
x, y = tile(0, 2, "FlyAtlas2, Fly Cell Atlas, modENCODE", "where and when each gene is on", ["expr"])
# body map: fly side outline with coloured organs
bx, by = x + 12.0, y + 17.0
ax.add_patch(Ellipse((bx - 6.0, by + 1.0), 4.2, 4.0, fc="#F3F3F3", ec=INK, lw=0.5, zorder=2))       # head
ax.add_patch(Ellipse((bx - 1.5, by + 0.5), 6.0, 5.6, fc="#F3F3F3", ec=INK, lw=0.5, zorder=2))       # thorax
ax.add_patch(Ellipse((bx + 5.0, by - 0.5), 9.0, 6.0, fc="#F3F3F3", ec=INK, lw=0.5, zorder=2))       # abdomen
ax.add_patch(Circle((bx - 6.5, by + 1.6), 1.0, fc=matplotlib.cm.viridis(0.95), ec="none", zorder=3))  # eye/brain
ax.add_patch(Ellipse((bx - 1.5, by + 0.6), 3.0, 2.6, fc=matplotlib.cm.viridis(0.55), ec="none", zorder=3))  # muscle
ax.add_patch(Ellipse((bx + 3.5, by - 0.3), 3.6, 1.6, fc=matplotlib.cm.viridis(0.2), ec="none", zorder=3))   # gut
ax.add_patch(Ellipse((bx + 7.0, by - 0.8), 2.6, 2.6, fc=matplotlib.cm.viridis(0.75), ec="none", zorder=3))  # fat body/ovary
T(bx, by - 5.5, "organs (body map)", 5.4)
# cells
cx_, cy_ = x + 30.0, y + 18.0
for k, (dx, dy, v) in enumerate([(-2.6, 1.8, 0.9), (0.4, 2.6, 0.2), (2.8, 0.6, 0.6), (-1.6, -1.4, 0.4), (1.4, -1.8, 0.95)]):
    ax.add_patch(Circle((cx_ + dx, cy_ + dy), 1.5, fc=matplotlib.cm.viridis(v), ec=INK, lw=0.3, zorder=3))
    ax.add_patch(Circle((cx_ + dx, cy_ + dy), 0.5, fc="white", ec="none", alpha=0.6, zorder=3.1))
T(cx_, cy_ - 5.5, "single cells", 5.4)
# young -> old
ox, oy = x + 41.0, y + 13.0
ax.add_patch(Rectangle((ox, oy), 3.0, 4.0, fc=matplotlib.cm.viridis(0.35), ec=INK, lw=0.3, zorder=3))
ax.add_patch(Rectangle((ox + 6.5, oy), 3.0, 9.5, fc=matplotlib.cm.viridis(0.85), ec=INK, lw=0.3, zorder=3))
ax.plot([ox - 0.8, ox + 10.3], [oy, oy], color=INK, lw=0.5)
arrow(ox + 3.6, oy + 6.2, ox + 6.0, oy + 9.0, lw=0.6, ms=5)
T(ox + 1.5, oy - 1.4, "young", 5.2); T(ox + 8.0, oy - 1.4, "old", 5.2)
T(ox + 4.75, oy - 4.1, "age change", 5.4)
# colour key
for k in range(6):
    ax.add_patch(Rectangle((x + 41.0 + k * 1.6, y + 26.0), 1.6, 1.4, fc=matplotlib.cm.viridis(k / 5), ec="none", zorder=3))
T(x + 40.4, y + 26.7, "low", 5.0, ha="right"); T(x + 51.0, y + 26.7, "high", 5.0, ha="left")

# 8 Alliance ----------------------------------------------------
x, y = tile(1, 2, "Alliance of Genome Resources", "the same gene in other species", ["orth"])
cx_, cy_ = x + 27.5, y + 16.0
fly(cx_, cy_ + 1.2, s=1.0, z=5)
def human(px, py, c=PURPLE):
    py = py + 1.0
    ax.add_patch(Circle((px, py + 2.6), 1.0, fc=c, ec="none", zorder=4))
    ax.add_patch(FancyBboxPatch((px - 1.3, py - 1.2), 2.6, 3.2, boxstyle="round,pad=0,rounding_size=1.0", fc=c, ec="none", zorder=4))
    for d in (-0.75, 0.75):
        ax.add_patch(Rectangle((px + d * 0.8 - 0.5, py - 3.0), 1.0, 2.2, fc=c, ec="none", zorder=4))
def mouse(px, py, c=PURPLE):
    px = px - 1.0
    ax.add_patch(Ellipse((px, py), 5.4, 3.2, fc=c, ec="none", zorder=4))
    ax.add_patch(Circle((px - 2.8, py + 1.0), 1.4, fc=c, ec="none", zorder=4))
    ax.add_patch(Circle((px - 2.4, py + 2.2), 0.9, fc=c, ec="white", lw=0.3, zorder=4.1))
    tt = np.linspace(0, 1, 30)
    ax.plot(px + 2.6 + 2.6 * tt, py - 0.6 + 0.8 * np.sin(tt * 5), color=c, lw=0.7, zorder=4)
def worm(px, py, c=ORANGE):
    tt = np.linspace(0, 1, 60)
    ax.plot(px - 4 + 8 * tt, py + 1.2 * np.sin(tt * 2.3 * np.pi), color=c, lw=2.4, solid_capstyle="round", zorder=4)
def yeast(px, py, c=ORANGE):
    ax.add_patch(Ellipse((px - 0.8, py), 4.2, 3.4, fc=c, ec=INK, lw=0.3, zorder=4))
    ax.add_patch(Ellipse((px + 2.0, py + 1.2), 2.2, 1.9, fc=c, ec=INK, lw=0.3, zorder=4.1))
spots = [(x + 9.0, y + 24.5, human, "human"), (x + 46.0, y + 24.5, mouse, "mouse"),
         (x + 9.0, y + 11.0, worm, "worm"), (x + 46.0, y + 11.0, yeast, "yeast")]
for px, py, fn, lab in spots:
    ax.plot([cx_, px], [cy_ + 0.5, py], color=GREY, lw=0.7, ls=(0, (2, 1)), zorder=2)
    rbox(px - 6.0, py - 4.6, 12.0, 8.6, "white", ec=LGREY, lw=0.4, r=1.2, z=3)
    fn(px, py + 0.4)
    T(px, py - 3.6, lab, 5.4, zorder=5)

# 9 AlphaFold ---------------------------------------------------
x, y = tile(2, 2, "AlphaFold Protein Structure Database", "version 6, predicted 3D shapes", ["shape"])
cx_, cy_ = x + 22.0, y + 17.0
# helices: coiled ribbons; sheet: arrows; loops: thin lines
def helix(x0, y0, x1, y1, c):
    t = np.linspace(0, 1, 160); px = x0 + (x1 - x0) * t; py = y0 + (y1 - y0) * t
    nx, ny = -(y1 - y0), (x1 - x0); L = np.hypot(nx, ny); nx, ny = nx / L, ny / L
    off = 1.5 * np.sin(t * 2 * np.pi * 4.5)
    front = np.cos(t * 2 * np.pi * 4.5) > 0
    xs, ys = px + nx * off, py + ny * off
    for i in range(len(t) - 1):
        ax.plot(xs[i:i + 2], ys[i:i + 2], color=c if front[i] else matplotlib.colors.to_hex(np.array(matplotlib.colors.to_rgb(c)) * 0.7),
                lw=1.8 if front[i] else 1.2, zorder=4 if front[i] else 3, solid_capstyle="round")
helix(cx_ - 12, cy_ + 6, cx_ - 2, cy_ + 9, BLUE)
helix(cx_ + 2, cy_ - 8, cx_ + 12, cy_ - 4, BLUE)
for k, (dy, d) in enumerate([(0, 1), (2.6, -1), (5.2, 1)]):
    xa, xb = (cx_ - 6, cx_ + 8) if d > 0 else (cx_ + 8, cx_ - 6)
    ax.add_patch(FancyArrowPatch((xa, cy_ - 2 + dy), (xb, cy_ - 2 + dy), arrowstyle="simple,head_length=1.2,head_width=1.6,tail_width=0.9",
                                 mutation_scale=1.6, fc=ORANGE, ec=INK, lw=0.3, zorder=3.5))
ax.plot([cx_ - 2, cx_ + 2, cx_ + 9, cx_ + 10], [cy_ + 9, cy_ + 8.5, cy_ + 5, cy_ + 3.2], color=GREY, lw=0.7, zorder=2.5)
ax.plot([cx_ - 6, cx_ - 9, cx_ - 4, cx_ + 2], [cy_ - 2, cy_ - 6, cy_ - 9, cy_ - 8], color=GREY, lw=0.7, zorder=2.5)
T(x + 46.5, y + 22.0, "helix", 5.4, color=BLUE); T(x + 46.5, y + 17.0, "sheet", 5.4, color="#9A6A00")
T(x + 46.5, y + 12.0, "loop", 5.4, color=GREY)

# ---------------------------------------------------------------- bottom: one row per fly gene
yb = 2.0
ax.plot([], [])
rbox(2.0, yb, W - 4.0, 22.0, "white", ec=INK, lw=0.6, r=2.2)
T(5.0, yb + 18.6, "Result: one row per fly gene (13,986 protein-coding genes)", 7.6, weight="bold", ha="left")
cols_ = [("gene", "", "#EDEDED", 13), ("labels", "", ORANGE, 18), ("tags", "", YELLOW, 18), ("loc", "", "#BBBBBB", 13),
         ("ai", "", BLUE, 16), ("partners", "", GREEN, 14), ("expr", "", SKY, 16), ("orth", "", PURPLE, 17), ("shape", "", VERM, 22)]
cx = 5.0
for key, val, c, w in cols_:
    lab = "gene" if key == "gene" else GIVES[key][0]
    rbox(cx, yb + 8.4, w, 6.0, c, ec=INK, lw=0.4, r=0.8, z=2)
    txtc = "white" if c in (BLUE, GREEN, PURPLE, VERM) else INK
    T(cx + w / 2, yb + 11.4, lab if key != "gene" else "gene", 5.9, color=txtc, weight="bold", zorder=3)
    # a fake data row under each column
    rbox(cx, yb + 2.4, w, 5.0, "white", ec=LGREY, lw=0.4, r=0.6, z=2)
    sample = {"gene": "FBgn ID", "labels": "yes / no / ?", "tags": "1,309 cols", "loc": "19 cols", "ai": "1,280 cols",
              "partners": "4 cols", "expr": "64 cols", "orth": "14 cols", "shape": "16 (tested apart)"}[key]
    T(cx + w / 2, yb + 4.9, sample, 5.3, style="italic" if key in ("gene",) else "normal", zorder=3)
    cx += w + 1.3
T(W - 4.0, yb + 18.6, "colours match the chips on each source", 5.6, ha="right", style="italic", color="#444444")

# arrows from the grid down into the row
for c_ in range(3):
    xx = X0 + c_ * (TW + GX) + TW / 2
    arrow(xx, Ytop - 3 * TH - 2 * GY - 0.3, xx, yb + 22.3, c="#555555", lw=1.3, ms=8)


def save(fig, name, dpi):
    fig.savefig(OUT / f"{name}.pdf")
    png = OUT / f"{name}_tmp.png"
    fig.savefig(png, dpi=dpi)
    im = Image.open(png).convert("RGB")
    im.save(OUT / f"{name}.tif", compression="tiff_lzw", dpi=(dpi, dpi))
    im.resize((int(im.width * 600 / dpi), int(im.height * 600 / dpi)), Image.LANCZOS).save(OUT / f"{name}_preview_600dpi.png", dpi=(600, 600))
    png.unlink(); plt.close(fig)
    print("saved", OUT / name, im.size, f"{dpi} dpi")


save(fig, "Fig2", 1200)
