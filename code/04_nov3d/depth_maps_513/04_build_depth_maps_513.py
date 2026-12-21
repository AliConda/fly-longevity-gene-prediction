"""
04_build_depth_maps_513.py  (Nov3D, ALL main-project proteins)

Builds the full dataset: for every protein, 6 depth maps of 513 x 513, all in the same fixed cube.

Per protein (same rules as test_lab scripts 01 and 02):
  1. Read all atoms from the AlphaFold tar (one protein per gene, the same one the main project uses).
  2. Centre + PCA rotate. Sign rule: PC1, PC2 point to the long-tail side (skew > 0); PC3 = PC1 x PC2 (det +1).
  3. Put it in the middle of ONE fixed cube: 513 x 513 x 513 voxels of 1 A.
     "Middle" = the middle of the protein's own box sits at the middle of the cube.
     513 = largest protein (508.9 A) + 2-voxel gap each side. Atoms are balls (C 1.7, N 1.55, O 1.52, S 1.8 A).
  4. Six maps, each 513 x 513, int16:
        0 x_from_minus  1 x_from_plus   (pixels [y, z])
        2 y_from_minus  3 y_from_plus   (pixels [x, z])
        4 z_from_minus  5 z_from_plus   (pixels [x, y])
     value = empty voxels before the ray hits the protein; -1 = ray misses.
     Computed straight from the atom balls (no 135M-voxel grid in memory); gives exactly the same
     answer as filling the voxel grid like script 02 (checked).

Storage (in Nov3D/depth_maps_513/data/):
  chunks/chunk_0000.npz ... : 100 proteins each; maps array shape (n, 6, 513, 513) int16, compressed
  chunks/chunk_0000.csv     : which protein is at which position in that chunk
  index.csv                 : all chunks' rows together: gene_id, uniprot, chunk file, position, sizes, eigenvalues
Resumable: chunks already on disk are skipped, so you can stop and re-run.

Run in Jupyter (all proteins):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/depth_maps_513/code/04_build_depth_maps_513.py"
Optional: a time limit in seconds (stops cleanly after that, re-run to continue):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/depth_maps_513/code/04_build_depth_maps_513.py" 3600

Load one protein later:
  import numpy as np, pandas as pd
  idx = pd.read_csv(".../depth_maps_513/data/index.csv")
  r = idx[idx.gene_id == "FBgn0003462"].iloc[0]
  maps = np.load(".../depth_maps_513/data/chunks/" + r.chunk_file)["maps"][r.position]   # (6, 513, 513)
"""
import sys, gzip, tarfile, csv, time
from pathlib import Path
import numpy as np

ROOT = Path(r"F:\Fly Longevity Gene Prediction")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[3]
TAR = ROOT / "data" / "raw" / "alphafold" / "UP000000803_7227_DROME_v6.tar"
OUR_GENES = ROOT / "data" / "features" / "features_3d_shape.csv"     # gene_id -> the UniProt we use (read only)
OUT = ROOT / "Nov3D" / "depth_maps_513" / "data"
CHUNKS = OUT / "chunks"

N = 513                                                   # cube side in voxels
VOXEL = 1.0                                               # A
MISS = -1
RADIUS = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8}
PER_CHUNK = 100
MAP_NAMES = ["x_from_minus", "x_from_plus", "y_from_minus", "y_from_plus", "z_from_minus", "z_from_plus"]


def read_atoms(raw):
    lines = [l for l in gzip.decompress(raw).decode().splitlines() if l.startswith("ATOM")]
    xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines])
    r = np.array([RADIUS.get(l[76:78].strip(), 1.7) for l in lines])
    plddt = np.array([float(l[60:66]) for l in lines])
    n_res = len({l[22:27] for l in lines})
    return xyz, r, plddt, n_res


def rotate(xyz):
    """centre + PCA + sign rule, exactly as 01_rotate_one_protein.py"""
    c = xyz - xyz.mean(0)
    vals, vecs = np.linalg.eigh(c.T @ c / len(c))
    order = np.argsort(vals)[::-1]
    vals, V = vals[order], vecs[:, order].copy()
    for k in (0, 1):
        if np.mean((c @ V[:, k]) ** 3) < 0:
            V[:, k] *= -1
    V[:, 2] = np.cross(V[:, 0], V[:, 1])
    return c @ V, vals


# pixel offsets around an atom centre: radius <= 1.8 A -> at most 3 pixels each way
OFF = np.array([(a, b) for a in range(-3, 4) for b in range(-3, 4)])


def depth_maps(g, r):
    """g = atom centres in voxel units (cube runs 0..N, voxel i has centre i + 0.5). Returns (6, N, N) int16."""
    out = np.full((6, N, N), MISS, dtype=np.int16)
    for a, (p, q) in enumerate([(1, 2), (0, 2), (0, 1)]):     # ray axis a, picture axes p, q
        pc = np.floor(g[:, [p, q]]).astype(int)                # pixel holding the atom centre
        pix = pc[:, None, :] + OFF[None, :, :]                 # atoms x 49 x 2 candidate pixels
        d2 = ((pix + 0.5 - g[:, None, [p, q]]) ** 2).sum(2)    # squared distance in the picture plane
        rr = (r / VOXEL)[:, None] ** 2
        h = np.sqrt(np.clip(rr - d2, 0, None))                 # half-length of the ball along the ray
        lo = np.ceil(g[:, None, a] - h - 0.5).astype(int)      # first voxel whose centre is inside the ball
        hi = np.floor(g[:, None, a] + h - 0.5).astype(int)     # last one
        ok = (d2 <= rr) & (lo <= hi) & (pix >= 0).all(2) & (pix < N).all(2)
        pj, pk, lo, hi = pix[..., 0][ok], pix[..., 1][ok], lo[ok], hi[ok]
        first = np.full((N, N), N, dtype=np.int32); np.minimum.at(first, (pj, pk), lo)
        last = np.full((N, N), -1, dtype=np.int32); np.maximum.at(last, (pj, pk), hi)
        hit = last >= 0
        out[2 * a][hit] = first[hit]                           # empties before first filled, from the minus end
        out[2 * a + 1][hit] = (N - 1 - last)[hit]              # from the plus end
    return out


def main(time_limit=None):
    t0 = time.time()
    CHUNKS.mkdir(parents=True, exist_ok=True)
    genes = []
    with open(OUR_GENES, newline="") as f:
        for row in csv.DictReader(f):
            if row["3d__uniprot"]:
                genes.append((row["gene_id"], row["3d__uniprot"]))
    genes.sort()
    n_chunks = (len(genes) + PER_CHUNK - 1) // PER_CHUNK
    print(f"{len(genes):,} proteins -> {n_chunks} chunks of {PER_CHUNK}. Cube {N}^3 at {VOXEL} A.")
    todo = [c for c in range(n_chunks) if not (CHUNKS / f"chunk_{c:04d}.csv").exists()]
    print(f"Chunks already done: {n_chunks - len(todo)}, to do: {len(todo)}")

    with tarfile.open(TAR, "r:") as tar:
        for c in todo:
            if time_limit and time.time() - t0 > time_limit:
                print("Time limit reached: re-run to continue."); break
            part = genes[c * PER_CHUNK:(c + 1) * PER_CHUNK]
            maps, rows = [], []
            for gene_id, uni in part:
                row = {"gene_id": gene_id, "uniprot": uni, "chunk_file": f"chunk_{c:04d}.npz"}
                try:
                    m = tar.getmember(f"AF-{uni}-F1-model_v6.pdb.gz")
                except KeyError:
                    row["status"] = "skipped: not in AlphaFold tar"; rows.append(row); continue
                xyz, r, plddt, n_res = read_atoms(tar.extractfile(m).read())
                R, vals = rotate(xyz)
                lo, hi = (R - r[:, None]).min(0), (R + r[:, None]).max(0)
                size = hi - lo
                if size.max() > N * VOXEL:
                    row["status"] = f"skipped: too big ({size.max():.1f} A)"; rows.append(row); continue
                shift = N * VOXEL / 2 - (lo + hi) / 2                # box middle -> cube middle
                g = (R + shift) / VOXEL
                mp = depth_maps(g, r)
                row.update({"status": "ok", "position": len(maps), "n_atoms": len(xyz), "n_amino_acids": n_res,
                            "plddt_mean": round(plddt.mean(), 1),
                            "size_x_A": round(size[0], 1), "size_y_A": round(size[1], 1), "size_z_A": round(size[2], 1),
                            "eig1": round(vals[0], 2), "eig2": round(vals[1], 2), "eig3": round(vals[2], 2),
                            "eig_ratio_12": round(vals[0] / vals[1], 3), "eig_ratio_23": round(vals[1] / vals[2], 3),
                            "min_depth": int(mp[mp >= 0].min())})
                maps.append(mp); rows.append(row)
            arr = np.stack(maps) if maps else np.zeros((0, 6, N, N), np.int16)
            np.savez_compressed(CHUNKS / f"chunk_{c:04d}.npz", maps=arr)
            with open(CHUNKS / f"chunk_{c:04d}.csv", "w", newline="") as f:   # written last = chunk finished
                w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
                w.writeheader(); w.writerows(rows)
            print(f"chunk {c + 1}/{n_chunks}: {len(maps)} proteins, {time.time() - t0:.0f} s")

    # ---------- index of everything done so far ----------
    done = sorted(CHUNKS.glob("chunk_*.csv"))
    allrows = [x for p in done for x in csv.DictReader(open(p, newline=""))]
    cols = list(dict.fromkeys(k for x in allrows for k in x))
    with open(OUT / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(allrows)
    ok = sum(x["status"] == "ok" for x in allrows)
    gb = sum(p.stat().st_size for p in CHUNKS.glob("*.npz")) / 1e9
    print(f"\nChunks done {len(done)}/{n_chunks}. Proteins with maps: {ok:,}. Skipped: {len(allrows) - ok}.")
    print(f"Disk used by maps: {gb:.2f} GB.  Index: {OUT / 'index.csv'}")
    for x in allrows:
        if x["status"] != "ok": print("  ", x["gene_id"], x["uniprot"], x["status"])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    main(float(args[0]) if args else None)
