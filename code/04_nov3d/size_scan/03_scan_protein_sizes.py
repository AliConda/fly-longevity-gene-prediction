"""
03_scan_protein_sizes.py  (Nov3D, ALL AlphaFold fly proteins, measuring only)

Goal: find how big ONE fixed cube must be to hold every protein after PCA alignment.

For every protein .pdb.gz in the AlphaFold tar (read straight from the tar, nothing unpacked):
  1. Read atoms: x, y, z, element (for ball size) and pLDDT (AlphaFold's confidence, 0-100, per atom).
  2. Three versions: all atoms / only atoms with pLDDT >= 50 / only pLDDT >= 70.
  3. For each version: centre, PCA, rotate (same as step 1; the sign rule doesn't change sizes, so skipped).
  4. Record box size in A along x, y, z = outer edge of atom balls (C 1.7, N 1.55, O 1.52, S 1.8 A),
     and max_side = the largest of the three. Cube side in voxels = ceil(max_side / 1 A) + 2*2 gap.
Also maps UniProt -> fly gene (FBgn) and flags the one protein per gene used in the main project.

Saves in Nov3D/size_scan/results/: protein_sizes.csv, max_side_hist.png, size_summary.txt

Run in Jupyter (takes a few minutes, prints progress):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/size_scan/code/03_scan_protein_sizes.py"
"""
import sys, gzip, tarfile, csv, time
from pathlib import Path
import numpy as np

ROOT = Path(r"F:\Fly Longevity Gene Prediction")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[3]
TAR = ROOT / "data" / "raw" / "alphafold" / "UP000000803_7227_DROME_v6.tar"
FB_UNIPROT = ROOT / "data" / "raw" / "flybase" / "fbgn_NAseq_Uniprot_fb_2026_03.tsv.gz"
OUR_GENES = ROOT / "data" / "features" / "features_3d_shape.csv"     # gene_id -> the UniProt we use
OUT = ROOT / "Nov3D" / "size_scan" / "results"

RADIUS = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8}
VOXEL, GAP = 1.0, 2
CUTS = [("all", 0), ("plddt50", 50), ("plddt70", 70)]

def load_id_maps():
    """UniProt -> FBgn (FlyBase table) and the one UniProt per gene used in the main project"""
    uni2fbgn = {}
    with gzip.open(FB_UNIPROT, "rt") as f:
        for line in f:
            if line.startswith("#"): continue
            p = line.rstrip("\r\n").split("\t")
            if len(p) > 5 and p[5] and p[1] == "Dmel":
                uni2fbgn.setdefault(p[5], set()).add(p[2])
    ours = {}
    with open(OUR_GENES, newline="") as f:
        for row in csv.DictReader(f):
            if row["3d__uniprot"]: ours[row["3d__uniprot"]] = row["gene_id"]

    return uni2fbgn, ours

def aligned_size(xyz, r):
    """PCA-align, return box size (x, y, z) in A including atom balls"""
    c = xyz - xyz.mean(0)
    vals, vecs = np.linalg.eigh(c.T @ c / len(c))
    rot = c @ vecs[:, ::-1]                               # PC1 -> x, PC2 -> y, PC3 -> z
    return (rot + r[:, None]).max(0) - (rot - r[:, None]).min(0), vals[::-1]

def measure(name, raw, uni2fbgn, ours):
    """one .pdb.gz -> one row of sizes"""
    uni = name.split("-")[1]
    lines = [l for l in gzip.decompress(raw).decode().splitlines() if l.startswith("ATOM")]
    xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines])
    plddt = np.array([float(l[60:66]) for l in lines])
    r = np.array([RADIUS.get(l[76:78].strip(), 1.7) for l in lines])
    n_res = len({l[22:27] for l in lines})
    fb = uni2fbgn.get(uni, set())
    row = {"uniprot": uni, "fragment": name.split("-")[2],
           "gene_id": ours.get(uni) or ";".join(sorted(fb)),
           "used_in_main_project": uni in ours,
           "n_amino_acids": n_res, "n_atoms": len(xyz), "plddt_mean": round(plddt.mean(), 1)}
    for tag, cut in CUTS:
        keep = plddt >= cut
        row[f"{tag}_n_atoms"] = int(keep.sum())
        if keep.sum() >= 4:
            size, vals = aligned_size(xyz[keep], r[keep])
            row.update({f"{tag}_x": round(size[0], 1), f"{tag}_y": round(size[1], 1),
                        f"{tag}_z": round(size[2], 1), f"{tag}_max_side": round(size.max(), 1),
                        f"{tag}_cube_voxels": int(np.ceil(size.max() / VOXEL)) + 2 * GAP})
    return row


def save_and_summarise(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r_ in rows for k in r_))
    with open(OUT / "protein_sizes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

    # ---------- summary ----------
    lines_out = []
    def say(s=""): print(s); lines_out.append(s)
    main = [r_ for r_ in rows if r_["used_in_main_project"]]
    say(f"Proteins in tar: {len(rows):,}   used in main project (1 per gene): {len(main):,}")
    say(f"Voxel {VOXEL} A, gap {GAP} -> cube side in voxels = ceil(max_side) + {2 * GAP}")
    for group_name, group in [("MAIN PROJECT proteins", main), ("ALL proteins in tar", rows)]:
        say(f"\n=== {group_name} ===")
        say(f"{'atoms kept':12s} {'n':>6s} {'min':>6s} {'median':>7s} {'95%':>6s} {'99%':>6s} {'max':>6s}   (max side, A)")
        for tag, cut in CUTS:
            v = np.array([r_[f"{tag}_max_side"] for r_ in group if f"{tag}_max_side" in r_])
            q = np.percentile(v, [0, 50, 95, 99, 100])
            say(f"{tag:12s} {len(v):6,d} {q[0]:6.0f} {q[1]:7.0f} {q[2]:6.0f} {q[3]:6.0f} {q[4]:6.0f}")
    for tag, cut in CUTS:
        say(f"\n10 largest proteins ({tag}, main project):")
        top = sorted([r_ for r_ in main if f"{tag}_max_side" in r_], key=lambda r_: -r_[f"{tag}_max_side"])[:10]
        for r_ in top:
            say(f"  {r_['gene_id']:12s} {r_['uniprot']:11s} {r_['n_amino_acids']:5d} aa  "
                f"max side {r_[f'{tag}_max_side']:6.0f} A  (x {r_[f'{tag}_x']:.0f}, y {r_[f'{tag}_y']:.0f}, "
                f"z {r_[f'{tag}_z']:.0f})  pLDDT mean {r_['plddt_mean']}")
    (OUT / "size_summary.txt").write_text("\n".join(lines_out) + "\n")

    try:
        import matplotlib
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
        for a, (tag, cut) in zip(ax, CUTS):
            v = np.array([r_[f"{tag}_max_side"] for r_ in main if f"{tag}_max_side" in r_])
            a.hist(v, bins=100, color="steelblue")
            for p, c in [(50, "green"), (95, "orange"), (99, "red")]:
                a.axvline(np.percentile(v, p), c=c, ls="--", label=f"{p}%: {np.percentile(v, p):.0f} A")
            a.set(title=f"{tag} ({len(v):,} proteins), max {v.max():.0f} A",
                  xlabel="max side of aligned box (A)", ylabel="proteins")
            a.legend()
        fig.suptitle("How big a cube is needed? (main project proteins, after PCA alignment)")
        fig.tight_layout(); fig.savefig(OUT / "max_side_hist.png", dpi=120)
        if "inline" in matplotlib.get_backend().lower(): plt.show()
        plt.close(fig)
    except ImportError:
        print("matplotlib not installed: histogram skipped")
    print(f"\nSaved in {OUT}: protein_sizes.csv, size_summary.txt, max_side_hist.png")


def main():
    uni2fbgn, ours = load_id_maps()
    rows, t0 = [], time.time()
    with tarfile.open(TAR, "r|") as tar:                  # stream: read the tar once, front to back
        for m in tar:
            if not m.name.endswith(".pdb.gz"): continue
            rows.append(measure(m.name, tar.extractfile(m).read(), uni2fbgn, ours))
            if len(rows) % 1000 == 0:
                print(f"{len(rows):,} proteins done, {time.time() - t0:.0f} s")
    print(f"Scanned {len(rows):,} proteins in {time.time() - t0:.0f} s")
    save_and_summarise(rows)


if __name__ == "__main__":
    main()
