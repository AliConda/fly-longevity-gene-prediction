"""Step 3. Figures 3-6, as GeroScience asks (Fig. 1 is made by 03b_make_fig1.py, Fig. 2 by 10_make_image_x_data_sources.py; renumbered 3 Dec 2026):
 - separate files named Fig1.tif ... (TIFF, RGB 8 bit, LZW) plus a vector PDF of each;
 - charts/diagrams (line art) at 1200 dpi; Fig. 6 contains depth images (combination art) at 600 dpi;
 - Arial (Liberation Sans, metrically identical, if Arial is absent), 7-9 pt at final size;
 - no titles inside figures; Okabe-Ito colour-blind-safe colours, plus hatching / direct labels.
Widths: 174 mm (double column) for all figures.
Needs step 1 first (reads publication/tables/*.csv).
Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/03_make_figures.py"
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from common import ROOT, EXP, PUB

OUT = PUB / "images"; OUT.mkdir(parents=True, exist_ok=True)
T = PUB / "tables"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.6})
MM = 1 / 25.4
ORANGE, SKY, BLUE, VERM, GREEN, GREY, INK = "#E69F00", "#56B4E9", "#0072B2", "#D55E00", "#009E73", "#9E9E9E", "#222222"

def save(fig, name, dpi):
    fig.savefig(OUT / f"{name}.pdf")
    png = OUT / f"{name}_tmp.png"
    fig.savefig(png, dpi=dpi)
    im = Image.open(png).convert("RGB")
    im.save(OUT / f"{name}.tif", compression="tiff_lzw", dpi=(dpi, dpi))
    # small preview for embedding in the Word file (600 dpi, keeps it sharp but small)
    im.resize((int(im.width * 600 / dpi), int(im.height * 600 / dpi)), Image.LANCZOS).save(OUT / f"{name}_preview_600dpi.png", dpi=(600, 600))
    png.unlink(); plt.close(fig)
    print("saved", name, im.size, f"{dpi} dpi")

# Fig. 1 (illustrated overview) is made by 03b_make_fig1.py

# ---------------- box / arrow helpers (used by Fig. 6)
def box(ax, x, y, w, h, text, fc="#FFFFFF", ec=INK, bold_first=True, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)
def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.8, color=INK))
L = "#FFF4DE"; F = "#E3F1FB"; M = "#E8F0F8"; S = "#FBE6DA"


# ---------------- Fig. 4 overall AP (line art)
m = pd.read_csv(T / "Table3_model_performance.csv")
m = m[m.group.fillna("clean") == "clean"].copy()
order = ["Cousin rule (no learning)", "Random forest (untuned)", "Paper count only", "XGBoost (untuned)", "RBF SVM (tuned)",
         "Neural network, flat (tuned)", "Neural network, branched (tuned)", "Linear SVM (tuned)", "XGBoost (tuned)",
         "Ensemble: XGBoost + linear SVM", "Ensemble: XGBoost + linear SVM + branched network"]
lab = {"Ensemble: XGBoost + linear SVM": "Ensemble: XGBoost + linear SVM", "Ensemble: XGBoost + linear SVM + branched network": "Ensemble: three tuned models",
       "Cousin rule (no learning)": "Orthologue rule (no learning)"}
m = m.set_index("model").loc[order].reset_index()
rand = float(pd.read_csv(T / "Table3_model_performance.csv").query("model=='Random ordering'").ap_mean.iloc[0])
col = [GREY, SKY, ORANGE] + [SKY] * 1 + [BLUE] * 5 + [VERM] * 2
col = [GREY, SKY, ORANGE, SKY, BLUE, BLUE, BLUE, BLUE, BLUE, VERM, VERM]
fig, ax = plt.subplots(figsize=(174 * MM, 80 * MM)); fig.subplots_adjust(left=0.30, right=0.97, top=0.97, bottom=0.14)
y = np.arange(len(m))[::-1]
bars = ax.barh(y, m.ap_mean, xerr=m.ap_sd, color=col, edgecolor="white", linewidth=0.6, height=0.7,
               error_kw=dict(lw=0.7, capsize=2, capthick=0.7, ecolor=INK))
bars[2].set_hatch("////"); bars[2].set_edgecolor("white")
for yi, v, s in zip(y, m.ap_mean, m.ap_sd): ax.text(v + s + 0.004, yi, f"{v:.3f}", va="center", fontsize=7)
ax.axvline(rand, ls=":", lw=0.8, color=INK); ax.text(rand + 0.002, len(m) - 0.45, f"random {rand:.3f}", fontsize=7, va="bottom")
ax.set_yticks(y); ax.set_yticklabels([lab.get(s, s) for s in m.model]); ax.set_xlim(0, 0.32); ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
ax.set_xlabel("Average precision, strong positives (mean ± SD over 5 family folds)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc=GREY, label="no-learning rule"), Patch(fc=ORANGE, hatch="////", ec="white", label="paper count only"),
                   Patch(fc=SKY, label="untuned model"), Patch(fc=BLUE, label="tuned model (nested CV)"), Patch(fc=VERM, label="rank-average ensemble")],
          loc="upper right", frameon=False, bbox_to_anchor=(1.0, 1.0))
save(fig, "Fig4", 1200)

# ---------------- Fig. 5 fame bands (line art)
b = pd.read_csv(T / "Table4_fame_bands.csv")
series = [("paper_count", "Paper count only", ORANGE, "////"), ("xgb_tuned", "XGBoost (tuned)", SKY, None),
          ("linear_svm_tuned", "Linear SVM (tuned)", BLUE, None), ("ensemble3", "Ensemble (3 tuned models)", VERM, None)]
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 70 * MM)); fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.27, wspace=0.28)
x = np.arange(len(b)); w = 0.2
for panel, ax in zip("ab", axs):
    for i, (c, nm, colr, h) in enumerate(series):
        v = b[c] if panel == "a" else b[c] / b.random
        ax.bar(x + (i - 1.5) * w, v, w * 0.92, color=colr, hatch=h, edgecolor="white", linewidth=0.5, label=nm)
    if panel == "a":
        ax.scatter(x, b.random, marker="_", s=120, color=INK, lw=1.2, zorder=3, label="Random")
        ax.set_ylabel("Average precision"); ax.set_ylim(0, 0.29)
    else:
        ax.axhline(1, ls=":", lw=0.8, color=INK); ax.set_ylabel("Average precision ÷ random"); ax.set_yscale("log"); ax.set_ylim(0.8, 30)
        ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(["1", "2", "5", "10", "20"])
    ax.set_xticks(x); ax.set_xticklabels([f"{r.band}\n{r.papers_min}–{r.papers_max:,}\nn+ = {r.strong_pos}" for r in b.itertuples()], fontsize=7)
    ax.set_xlabel("Study-intensity band (papers per gene; strong positives)", labelpad=3)
    ax.text(-0.13 if panel == "a" else -0.12, 1.06, panel, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.53, 1.0), columnspacing=1.2, handlelength=1.6)
save(fig, "Fig5", 1200)

# ---------------- Fig. 3 drop-one / only-one group (line art)
d = pd.read_csv(EXP / "exp_2b_drop_one_group/results/drop_one_group.csv")
full = float(d.query("run=='full'").AP.iloc[0])
gname = {"job": "Function tags", "protein_ai": "ESM-2 embedding", "friends": "Interaction partners", "body_map": "Expression",
         "location": "Location", "cousins": "Orthologues"}
grp = ["job", "protein_ai", "friends", "body_map", "location", "cousins"]
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 62 * MM), sharey=True); fig.subplots_adjust(left=0.17, right=0.98, top=0.86, bottom=0.18, wspace=0.08)
for ax, kind, colr, pl in [(axs[0], "without", BLUE, "a"), (axs[1], "only", SKY, "b")]:
    v = [float(d.loc[d.run == f"{kind} {g}", "AP"].iloc[0]) for g in grp]; n = [int(d.loc[d.run == f"{kind} {g}", "features"].iloc[0]) for g in grp]
    yy = np.arange(len(grp))[::-1]
    ax.barh(yy, v, color=colr, height=0.65, edgecolor="white")
    for yi, vi, ni in zip(yy, v, n):
        ax.text(vi + 0.003, yi, f"{vi:.3f}", va="center", ha="left", fontsize=7, zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.4))
    ax.axvline(full, ls="--", lw=0.8, color=INK); ax.axvline(rand, ls=":", lw=0.8, color=INK)
    ax.text(full + 0.002, len(grp) - 0.35, f"all features {full:.3f}", fontsize=6.5, ha="left", va="bottom")
    ax.text(rand + 0.002, len(grp) - 0.35, "random", fontsize=6.5, ha="left", va="bottom")
    ax.set_ylim(-0.6, len(grp) + 0.25)
    ax.set_xlim(0, 0.27); ax.set_xlabel("Average precision, strong positives")
    ax.set_title("Model trained without this group" if kind == "without" else "Model trained on this group only", fontsize=8, pad=12)
    ax.text(-0.04 if pl == "b" else -0.30, 1.13, pl, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
axs[0].set_yticks(np.arange(len(grp))[::-1]); axs[0].set_yticklabels([gname[g] for g in grp])
save(fig, "Fig3", 1200)

# ---------------- Fig. 6 depth maps (combination art: images + lettering), 600 dpi
D = ROOT / "Nov3D/test_lab/results/FBgn0003462/depth_maps"
names = [("x_from_minus", "x, − end"), ("x_from_plus", "x, + end"), ("y_from_minus", "y, − end"), ("y_from_plus", "y, + end"), ("z_from_minus", "z, − end"), ("z_from_plus", "z, + end")]
nov = pd.read_csv(T / "Table6_depth_map_experiments.csv")
fig = plt.figure(figsize=(174 * MM, 120 * MM))
cmap = matplotlib.colormaps["cividis_r"].copy(); cmap.set_bad("white")
W = 0.135; X0 = 0.045; GAP = (0.98 - X0 - 6 * W) / 5
for i, (f, t) in enumerate(names):
    a = np.load(D / f"{f}.npy").astype(float); a[a < 0] = np.nan
    ax = fig.add_axes([X0 + i * (W + GAP), 0.66, W, 0.27])
    im = ax.imshow(a.T, cmap=cmap, vmin=0, vmax=42, origin="lower", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=7.5, pad=2)
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.5)
fig.text(0.01, 0.975, "a", fontsize=10, fontweight="bold", va="top")
cax = fig.add_axes([0.30, 0.615, 0.40, 0.016]); cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.set_label("empty 1-Å voxels before the surface (white = ray misses the protein)", fontsize=7, labelpad=2); cb.ax.tick_params(labelsize=7, width=0.5); cb.outline.set_linewidth(0.5)
# b: network schematic
axb = fig.add_axes([0.01, 0.08, 0.31, 0.40]); axb.set_xlim(-0.01, 1.03); axb.set_ylim(0, 1); axb.axis("off")
fig.text(0.01, 0.50, "b", fontsize=10, fontweight="bold", va="top")
for j, t in enumerate(["x pair", "y pair", "z pair"]):
    yb = 0.74 - j * 0.33
    box(axb, 0.00, yb, 0.30, 0.22, f"{t}\n2 × 513 × 513", "#FFFFFF", fs=6.5)
    box(axb, 0.38, yb, 0.27, 0.22, "ResNet\n128 values", F, fs=6.5)
    arrow(axb, 0.30, yb + 0.11, 0.38, yb + 0.11); arrow(axb, 0.65, yb + 0.11, 0.73, 0.52)
box(axb, 0.73, 0.38, 0.27, 0.28, "merge 384\n→ 64\n→ score", M, fs=6.5)
# c: enzyme sanity
axc = fig.add_axes([0.42, 0.13, 0.22, 0.35])
fig.text(0.335, 0.50, "c", fontsize=10, fontweight="bold", va="top")
r_net = nov[(nov.metric == "ROC AUC") & nov.experiment.str.contains("3-ResNet")].iloc[0]; r_len = nov[nov.experiment.str.startswith("Protein length")].iloc[0]
vals = [r_len.value, r_net.value]; sds = [r_len.sd, r_net.sd]
axc.bar([0, 1], vals, yerr=sds, color=[GREY, BLUE], width=0.6, error_kw=dict(lw=0.7, capsize=2), edgecolor="white")
for xi, v, sd in zip([0, 1], vals, sds): axc.text(xi, v + sd + 0.012, f"{v:.2f}", ha="center", fontsize=7)
axc.axhline(0.5, ls=":", lw=0.8, color=INK); axc.set_ylim(0.4, 0.9); axc.set_xticks([0, 1]); axc.set_xticklabels(["protein\nlength only", "depth-map\nnetwork"])
axc.set_ylabel("ROC AUC, enzyme vs not enzyme")
# d: ageing
axd = fig.add_axes([0.75, 0.13, 0.235, 0.35])
fig.text(0.685, 0.50, "d", fontsize=10, fontweight="bold", va="top")
r_age = nov[nov.experiment.str.contains("ageing")].iloc[0]
wo = nov[nov.experiment.str.contains("without_net")].iloc[0]; wi = nov[nov.experiment.str.contains("with_net")].iloc[0]
vals = [r_age.reference, r_age.value, wo.value, wi.value]; sds = [0, r_age.sd, wo.sd, wi.sd]
axd.bar(range(4), vals, yerr=sds, color=[GREY, BLUE, SKY, VERM], width=0.65, error_kw=dict(lw=0.7, capsize=2), edgecolor="white")
for xi, v, sd in zip(range(4), vals, sds): axd.text(xi, v + sd + 0.006, f"{v:.3f}", ha="center", fontsize=6.5)
axd.set_xticks(range(4)); axd.set_xticklabels(["random", "depth\nmaps", "XGBoost", "XGBoost\n+ maps"], fontsize=6.5)
axd.set_ylabel("AP, strong positives"); axd.set_ylim(0, 0.25)
save(fig, "Fig6", 600)
