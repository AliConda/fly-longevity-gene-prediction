"""
01_rotate_one_protein.py  (Nov3D test lab, ONE protein only)

What it does:
  1. Finds the protein's AlphaFold file inside the big AlphaFold .tar (no unpacking of the whole tar).
  2. Reads every atom's x, y, z  ->  matrix P  (n_atoms x 3).
  3. Centres it: subtract the mean of each column (protein's centre goes to 0,0,0).
  4. PCA: covariance (3x3) -> eigenvalues + eigenvectors. Sort big -> small.
  5. Sign rule: PC1 and PC2 point toward the side with the long tail of atoms (positive skew).
     PC3 = PC1 x PC2 (cross product), so the result is always a real rotation (det = +1, never a mirror).
  6. Rotated = centred @ V      (PC1 -> x, PC2 -> y, PC3 -> z)
  7. Checks all pairwise atom distances are unchanged.
  8. Saves: original.pdb, rotated.pdb, rotated_coords.csv, summary.txt, before_after.png

Run in Jupyter:
  %run "F:/Fly Longevity Gene Prediction/Nov3D/test_lab/code/01_rotate_one_protein.py" FBgn0003462
Argument = a fly gene id (FBgn...) or a UniProt id (e.g. P61851). Default = Sod1 (FBgn0003462).
"""
import sys, gzip, tarfile, io, csv
from pathlib import Path
import numpy as np

# ---------- paths ----------
ROOT = Path(r"F:\Fly Longevity Gene Prediction")
if not ROOT.exists():                                   # lets the same file run on Linux/VM too
    ROOT = Path(__file__).resolve().parents[3]
TAR = ROOT / "data" / "raw" / "alphafold" / "UP000000803_7227_DROME_v6.tar"
GENE_TO_UNIPROT = ROOT / "data" / "features" / "features_3d_shape.csv"   # gene_id -> 3d__uniprot (read only)
OUT_ROOT = ROOT / "Nov3D" / "test_lab" / "results"

# ---------- 1. which protein ----------
args = [a for a in sys.argv[1:] if not a.startswith("-")]
wanted = args[0] if args else "FBgn0003462"             # Sod1, small and well folded
gene_id, uniprot = None, wanted
if wanted.startswith("FBgn"):
    gene_id = wanted
    with open(GENE_TO_UNIPROT, newline="") as f:
        for row in csv.DictReader(f):
            if row["gene_id"] == wanted:
                uniprot = row["3d__uniprot"]
                break
        else:
            sys.exit(f"{wanted} has no AlphaFold protein in features_3d_shape.csv")
print(f"Protein: gene {gene_id}  UniProt {uniprot}")

# ---------- 2. pull its .pdb.gz out of the tar ----------
member_name = f"AF-{uniprot}-F1-model_v6.pdb.gz"
with tarfile.open(TAR, "r:") as tar:
    try:
        member = tar.getmember(member_name)              # first call scans the tar index (~10-60 s)
    except KeyError:
        sys.exit(f"{member_name} not in the AlphaFold tar")
    pdb_text = gzip.decompress(tar.extractfile(member).read()).decode()

lines = pdb_text.splitlines()
atom_idx = [i for i, l in enumerate(lines) if l.startswith(("ATOM", "HETATM"))]
P = np.array([[float(lines[i][30:38]), float(lines[i][38:46]), float(lines[i][46:54])]
              for i in atom_idx])                         # n_atoms x 3
res_num = np.array([int(lines[i][22:26]) for i in atom_idx])
print(f"Atoms: {len(P):,}   residues (amino acids): {res_num.max()}")

# ---------- 3. centre ----------
centre = P.mean(axis=0)
C = P - centre
print(f"Centre (mean x,y,z) before: {np.round(centre, 3)}   -> moved to 0,0,0")

# ---------- 4. PCA ----------
cov = C.T @ C / len(C)                                   # 3 x 3
eigvals, eigvecs = np.linalg.eigh(cov)                   # eigh gives small -> big
order = np.argsort(eigvals)[::-1]
eigvals, V = eigvals[order], eigvecs[:, order].copy()    # columns of V = PC1, PC2, PC3
print("Eigenvalues (spread along each axis, A^2):", np.round(eigvals, 2))
print("Std dev along each axis (A):              ", np.round(np.sqrt(eigvals), 2))
r12, r23 = eigvals[0] / eigvals[1], eigvals[1] / eigvals[2]
print(f"Ratios: PC1/PC2 = {r12:.2f}   PC2/PC3 = {r23:.2f}   (close to 1.0 = axes unstable)")
warn = []
if r12 < 1.1: warn.append("PC1 and PC2 nearly equal: x/y direction is unstable")
if r23 < 1.1: warn.append("PC2 and PC3 nearly equal: y/z direction is unstable")
for w in warn: print("WARNING:", w)

# ---------- 5. sign rule ----------
skew_before = []
for k in (0, 1):                                         # PC1, PC2
    proj = C @ V[:, k]
    s = np.mean(proj ** 3)                               # third moment = which side has the long tail
    skew_before.append(s)
    if s < 0:
        V[:, k] *= -1                                    # flip so the long tail is on the + side
V[:, 2] = np.cross(V[:, 0], V[:, 1])                     # PC3 fixed by right-hand rule -> det = +1
det = np.linalg.det(V)
flips = ["flipped" if s < 0 else "kept" for s in skew_before]
print(f"Sign rule: PC1 {flips[0]}, PC2 {flips[1]} (long tail on + side); PC3 = PC1 x PC2")
print(f"Determinant of rotation = {det:+.6f}   (+1 = real rotation, no mirror)")

# ---------- 6. rotate ----------
R = C @ V                                                # n_atoms x 3, PC1 = x, PC2 = y, PC3 = z
skew_after = [np.mean(R[:, k] ** 3) for k in range(3)]
print("Spread after (variance of x, y, z):", np.round(R.var(axis=0), 2), "  should match eigenvalues")
print("Extent after (max - min of x, y, z, A):", np.round(R.max(0) - R.min(0), 1))

# ---------- 7. distance check ----------
max_diff = 0.0
for s in range(0, len(P), 500):                          # in chunks so big proteins fit in memory
    d_before = np.linalg.norm(P[s:s+500, None, :] - P[None, :, :], axis=2)
    d_after = np.linalg.norm(R[s:s+500, None, :] - R[None, :, :], axis=2)
    max_diff = max(max_diff, np.abs(d_before - d_after).max())
n_pairs = len(P) * (len(P) - 1) // 2
print(f"Distance check: {n_pairs:,} atom pairs, biggest change = {max_diff:.2e} A  ->",
      "PASS" if max_diff < 1e-6 else "FAIL")

# ---------- 8. save ----------
out = OUT_ROOT / (gene_id or uniprot)
out.mkdir(parents=True, exist_ok=True)

def write_pdb(path, xyz):
    new = list(lines)
    for j, i in enumerate(atom_idx):
        l = new[i]
        new[i] = l[:30] + f"{xyz[j,0]:8.3f}{xyz[j,1]:8.3f}{xyz[j,2]:8.3f}" + l[54:]
    path.write_text("\n".join(new) + "\n")

(out / "original.pdb").write_text(pdb_text)
write_pdb(out / "rotated.pdb", R)

with open(out / "rotated_coords.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["atom_name", "residue_name", "chain", "residue_number",
                "x_before", "y_before", "z_before", "x_after", "y_after", "z_after"])
    for j, i in enumerate(atom_idx):
        l = lines[i]
        w.writerow([l[12:16].strip(), l[17:20], l[21], res_num[j],
                    *np.round(P[j], 3), *np.round(R[j], 3)])

summary = [
    f"gene_id: {gene_id}", f"uniprot: {uniprot}", f"source: {TAR.name} / {member_name}",
    f"n_atoms: {len(P)}", f"n_residues: {res_num.max()}",
    f"centre_before: {centre.tolist()}",
    f"eigenvalues: {eigvals.tolist()}", f"ratio_PC1_PC2: {r12}", f"ratio_PC2_PC3: {r23}",
    f"warnings: {warn or 'none'}",
    "sign_rule: PC1, PC2 flipped so third moment (skew) > 0; PC3 = PC1 x PC2",
    f"PC1: {flips[0]}, PC2: {flips[1]}", f"skew_after_xyz: {skew_after}",
    f"rotation_matrix_V (columns = PC1, PC2, PC3): {V.tolist()}", f"determinant: {det}",
    f"max_pairwise_distance_change: {max_diff}",
]
(out / "summary.txt").write_text("\n".join(summary) + "\n")

try:                                                     # before/after picture
    import matplotlib
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.5))
    pairs = [(0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z")]
    lim = np.abs(np.vstack([C, R])).max() * 1.05
    for row, (xyz, name) in enumerate([(C, "Before (centred only)"), (R, "After PCA rotation")]):
        for col, (a, b, la, lb) in enumerate(pairs):
            sc = ax[row, col].scatter(xyz[:, a], xyz[:, b], c=res_num, s=2, cmap="viridis")
            ax[row, col].set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
                             xlabel=f"{la} (A)", ylabel=f"{lb} (A)", title=f"{name}: {la}-{lb} view")
            ax[row, col].axhline(0, c="grey", lw=.5); ax[row, col].axvline(0, c="grey", lw=.5)
    fig.colorbar(sc, ax=ax, shrink=.6, label="amino acid position (start -> end of chain)")
    fig.suptitle(f"{gene_id or ''} {uniprot}: {len(P):,} atoms, eigenvalues {np.round(eigvals,1)}")
    fig.savefig(out / "before_after.png", dpi=130, bbox_inches="tight")
    if "inline" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)
except ImportError:
    print("matplotlib not installed: picture skipped")

print(f"\nSaved to: {out}")
for p in sorted(out.iterdir()):
    print("  ", p.name)
