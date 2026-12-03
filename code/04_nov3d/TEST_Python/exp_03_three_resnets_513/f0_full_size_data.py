"""
f0_full_size_data.py  (TEST_Python, exp_03 + exp_04)  - full 513 x 513 depth maps without needing 43 GB of RAM.

All 13,591 proteins at full size = 43 GB, too big for memory. But most of each map is -1 (miss):
the protein sits in a small patch in the middle. So for each protein and each of its 6 maps we keep only
the smallest rectangle that holds every hit pixel, plus where it sits. That is ~1.7 GB for everything.
When the network asks for a batch, the full 513 x 513 maps are rebuilt exactly (everything outside the
rectangle is -1, as in the original). Nothing is shrunk or changed: same numbers as depth_maps_513.

Not run on its own: exp_03 f1 and exp_04 g1 load it. Loading all chunks takes about 1-2 minutes.
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd

N = 513
ROOT = Path(r"F:\Fly Longevity Gene Prediction")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[4]
MAPS = ROOT / "Nov3D" / "depth_maps_513" / "data"


class FullSizeMaps:
    """Behaves like an int16 array of shape (n_genes, 6, 513, 513): X[list_of_rows] gives full maps."""

    def __init__(self, gene_ids):
        t0 = time.time()
        idx = pd.read_csv(MAPS / "index.csv")
        idx = idx[idx.status == "ok"].drop_duplicates("gene_id").set_index("gene_id").reindex(gene_ids)
        if idx.chunk_file.isna().any():
            raise ValueError(f"{idx.chunk_file.isna().sum()} genes have no depth maps")
        self.crops = [None] * len(gene_ids)                 # per gene: 6 x (row0, col0, small array)
        self.nbytes = 0
        row_of = {g: i for i, g in enumerate(gene_ids)}
        chunks = idx.groupby("chunk_file")
        for j, (ch, part) in enumerate(chunks):
            try:
                maps = np.load(MAPS / "chunks" / ch)["maps"]
            except Exception as e:
                raise RuntimeError(f"{ch} can't be read ({e}). Re-run depth_maps_513/code/04_build_depth_maps_513.py")
            for g, pos in zip(part.index, part.position.astype(int)):
                six = []
                for mp in maps[pos]:
                    hit = mp >= 0
                    r = np.where(hit.any(1))[0]; c = np.where(hit.any(0))[0]
                    crop = mp[r[0]:r[-1] + 1, c[0]:c[-1] + 1].copy()
                    six.append((r[0], c[0], crop)); self.nbytes += crop.nbytes
                self.crops[row_of[g]] = six
            if j % 20 == 0:
                print(f"  loading full-size maps: chunk {j + 1}/{chunks.ngroups}  {time.time() - t0:.0f} s")
        self.shape = (len(gene_ids), 6, N, N)
        print(f"Full-size maps ready: {len(gene_ids):,} proteins, {self.nbytes / 1e9:.2f} GB in memory, "
              f"{time.time() - t0:.0f} s")

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        rows = np.atleast_1d(rows)
        out = np.full((len(rows), 6, N, N), -1, dtype=np.int16)
        for i, g in enumerate(rows):
            for m, (r0, c0, crop) in enumerate(self.crops[g]):
                out[i, m, r0:r0 + crop.shape[0], c0:c0 + crop.shape[1]] = crop
        return out

    def subset(self, rows):
        """a smaller FullSizeMaps holding only these rows (used by the quick test)"""
        new = object.__new__(FullSizeMaps)
        new.crops = [self.crops[r] for r in rows]
        new.nbytes = sum(c[2].nbytes for six in new.crops for c in six)
        new.shape = (len(rows), 6, N, N)
        return new


def check_exact(X, gene_ids, n=3):
    """rebuild a few proteins and compare with the original 513 file, pixel by pixel"""
    idx = pd.read_csv(MAPS / "index.csv").drop_duplicates("gene_id").set_index("gene_id")
    for i in np.linspace(0, len(gene_ids) - 1, n).astype(int):
        r = idx.loc[gene_ids[i]]
        orig = np.load(MAPS / "chunks" / r.chunk_file)["maps"][int(r.position)]
        assert np.array_equal(orig, X[[i]][0]), f"rebuild differs for {gene_ids[i]}"
    print(f"Exact-rebuild check on {n} proteins: identical to depth_maps_513")
