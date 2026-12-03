"""
t1_make_images.py  (TEST_Python, exp_01)  - shrink the 513 x 513 depth maps to IMG x IMG images

For every protein in Nov3D/depth_maps_513/data:
  1. Drop the last row/column (513 -> 512). The edge is always empty (2-voxel gap), so nothing is lost.
  2. Cut each 512 x 512 map into blocks of (512/IMG) x (512/IMG) pixels and keep the NEAREST surface
     in each block (smallest depth among pixels that hit). A block where every ray misses stays -1.
  3. Save int16, same order as the 513 chunks, one file per chunk (resumable: finished chunks are skipped).

Output: Nov3D/TEST_Python/data/images_<IMG>/chunk_XXXX.npy  shape (n, 6, IMG, IMG), -1 = miss
        Nov3D/TEST_Python/data/images_<IMG>/genes.csv         which gene is in which row
Run (about 5-10 min, reads the 0.4 GB dataset once):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_01_three_resnets/code/t1_make_images.py"
"""
import sys, csv, time
from pathlib import Path
import numpy as np

IMG = 128                       # <<< IMAGE SIZE SETTING: 128, 256 or 512 (512 / IMG must be a whole number)

ROOT = Path(r"F:\Fly Longevity Gene Prediction")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "Nov3D" / "depth_maps_513" / "data"
OUT = ROOT / "Nov3D" / "TEST_Python" / "data" / f"images_{IMG}"
assert 512 % IMG == 0, "IMG must divide 512"
F = 512 // IMG
BIG = np.int16(32767)


def shrink(maps):
    """(n, 6, 513, 513) int16 -> (n, 6, IMG, IMG): nearest surface per block, -1 if all miss"""
    m = maps[:, :, :512, :512]
    m = np.where(m < 0, BIG, m)
    m = m.reshape(m.shape[0], 6, IMG, F, IMG, F).min(axis=(3, 5))
    return np.where(m == BIG, -1, m).astype(np.int16)


def file_ok(path, n_expected):
    """True if the .npy file is complete (right shape); a half-written file from a stopped run fails here"""
    try:
        return np.load(path, mmap_mode="r").shape == (n_expected, 6, IMG, IMG)
    except Exception:
        return False


def main(max_chunks=None):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(SRC / "index.csv", newline="")))
    chunks = sorted({r["chunk_file"] for r in rows})[:max_chunks]
    n_in = {}
    for r in rows: n_in[r["chunk_file"]] = n_in.get(r["chunk_file"], 0) + (r["status"] == "ok")
    print(f"{len(rows):,} proteins in {len(chunks)} chunks. {513}x{513} -> {IMG}x{IMG} (blocks of {F}x{F}).")
    for i, ch in enumerate(chunks):
        out = OUT / ch.replace(".npz", ".npy")
        if out.exists() and file_ok(out, n_in[ch]): continue
        if out.exists(): print(f"  {out.name} is incomplete (stopped run?) -> redoing it")
        small = shrink(np.load(SRC / "chunks" / ch)["maps"])
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, small)                                  # write to a temp name first,
        tmp.replace(out)                                     # then rename: a stopped run never leaves a half file
        if i % 10 == 0: print(f"  chunk {i + 1}/{len(chunks)}  {time.time() - t0:.0f} s")
    done = {ch for ch in n_in if file_ok(OUT / ch.replace(".npz", ".npy"), n_in[ch])}
    keep = [r for r in rows if r["chunk_file"] in done and r["status"] == "ok"]
    with open(OUT / "genes.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["gene_id", "uniprot", "image_file", "position"])
        for r in keep: w.writerow([r["gene_id"], r["uniprot"], r["chunk_file"].replace(".npz", ".npy"), r["position"]])
    size = sum(p.stat().st_size for p in OUT.glob("*.npy")) / 1e9
    print(f"Done: {len(keep):,} proteins, {len(done)} chunk files, {size:.2f} GB in {OUT}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    main(int(args[0]) if args else None)
