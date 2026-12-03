"""
02_depth_maps_one_protein.py  (Nov3D test lab, ONE protein only)

Needs step 1 first (uses test_lab/results/<id>/rotated.pdb).

What it does:
  1. Reads the rotated atoms (x, y, z + element C/N/O/S).
  2. Voxel size = 1 A. Each atom is a ball of its real size (radius C 1.7, N 1.55, O 1.52, S 1.8 A).
     A voxel is "filled" if its centre is inside any atom ball.
  3. Box (not a cube): tight around the protein, plus 2 empty voxels to every wall.
     Box size differs per axis (long along x, because PCA put the longest axis on x).
  4. Shoots straight rays through the box along each axis, from both ends -> 6 depth maps:
        x_from_minus, x_from_plus  : shape (ny, nz)  looking along x
        y_from_minus, y_from_plus  : shape (nx, nz)  looking along y
        z_from_minus, z_from_plus  : shape (nx, ny)  looking along z
     Pixel value = number of empty voxels before the ray hits the protein (minimum 2, the gap).
     Ray that never hits the protein = -1.
  5. Saves: voxels.npy (the 3D True/False box), depth_maps/*.npy (6 maps), depth_maps.png, depth_summary.txt

Run in Jupyter:
  %run "F:/Fly Longevity Gene Prediction/Nov3D/test_lab/code/02_depth_maps_one_protein.py" A0A0A1EI90
Argument = the same id you gave step 1 (its folder name in test_lab).
"""
import sys
from pathlib import Path
import numpy as np

VOXEL = 1.0                                              # A per voxel
GAP = 2                                                  # empty voxels to each wall
MISS = -1                                                # value for rays that miss
RADIUS = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8}      # A (van der Waals radius)

HERE = Path(r"F:\Fly Longevity Gene Prediction\Nov3D\test_lab\code")   # copy in publication\python_code: points at the original folder
args = [a for a in sys.argv[1:] if not a.startswith("-")]
pid = args[0] if args else "FBgn0003462"
folder = HERE.parent / "results" / pid
pdb = folder / "rotated.pdb"
if not pdb.exists():
    sys.exit(f"{pdb} not found: run 01_rotate_one_protein.py {pid} first")

# ---------- 1. read rotated atoms ----------
xyz, elem = [], []
for l in pdb.read_text().splitlines():
    if l.startswith(("ATOM", "HETATM")):
        xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        e = l[76:78].strip() or l[12:16].strip()[0]
        elem.append(e)
xyz = np.array(xyz)
elem = np.array(elem)
r = np.array([RADIUS.get(e, 1.7) for e in elem])         # unknown element -> 1.7
unknown = sorted(set(elem) - set(RADIUS))
print(f"Protein {pid}: {len(xyz):,} atoms  " +
      ", ".join(f"{e} {np.sum(elem == e):,}" for e in sorted(set(elem))))
if unknown: print("Elements without a radius (given 1.7 A):", unknown)

# ---------- 2+3. box ----------
lo = (xyz - r[:, None]).min(0)                           # outer surface of atom balls
hi = (xyz + r[:, None]).max(0)
n_inside = np.ceil((hi - lo) / VOXEL).astype(int)        # voxels needed to hold the protein
shape = n_inside + 2 * GAP                               # (nx, ny, nz)
origin = lo - GAP * VOXEL                                # corner of the box (A)
print(f"Voxel size {VOXEL} A, gap {GAP} voxels. Box (nx, ny, nz) = {tuple(int(s) for s in shape)} "
      f"= {np.prod(shape):,} voxels")

# ---------- fill voxels ----------
vox = np.zeros(shape, dtype=bool)
for (cx, cy, cz), rad in zip(xyz, r):
    # small block of voxels around this atom
    i0 = np.floor(([cx, cy, cz] - rad - origin) / VOXEL).astype(int)
    i1 = np.ceil(([cx, cy, cz] + rad - origin) / VOXEL).astype(int)
    i0 = np.maximum(i0, 0); i1 = np.minimum(i1, shape)
    gx = origin[0] + (np.arange(i0[0], i1[0]) + 0.5) * VOXEL   # voxel centres
    gy = origin[1] + (np.arange(i0[1], i1[1]) + 0.5) * VOXEL
    gz = origin[2] + (np.arange(i0[2], i1[2]) + 0.5) * VOXEL
    d2 = (gx[:, None, None] - cx) ** 2 + (gy[None, :, None] - cy) ** 2 + (gz[None, None, :] - cz) ** 2
    vox[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] |= d2 <= rad ** 2
print(f"Filled voxels: {vox.sum():,} of {vox.size:,} ({100 * vox.mean():.1f}%)  "
      f"~ protein volume {vox.sum() * VOXEL ** 3:,.0f} A^3")

# ---------- 4. six depth maps ----------
def depth_from_start(v, axis):
    """empty voxels before first filled voxel along axis; MISS if none"""
    hit = v.any(axis=axis)
    d = np.argmax(v, axis=axis).astype(np.int32)         # index of first True = number of empties before it
    d[~hit] = MISS
    return d

maps = {}
for a, name in enumerate("xyz"):
    maps[f"{name}_from_minus"] = depth_from_start(vox, a)
    maps[f"{name}_from_plus"] = depth_from_start(np.flip(vox, axis=a), a)
# map index order: x maps are [y, z], y maps are [x, z], z maps are [x, y]  (same pixel grid for both ends)

# ---------- checks ----------
print("\nMap             shape        hit rays   min depth  max depth")
for k, m in maps.items():
    h = m[m != MISS]
    print(f"{k:14s}  {str(m.shape):11s}  {h.size:8,}   {h.min():9d}  {h.max():9d}")
ok = True
for a, name in enumerate("xyz"):
    lo_m, hi_m = maps[f"{name}_from_minus"], maps[f"{name}_from_plus"]
    same_hits = np.array_equal(lo_m == MISS, hi_m == MISS)          # both ends see the same outline
    fits = np.all((lo_m + hi_m)[lo_m != MISS] <= shape[a] - 1)      # front + back gap leave room for >=1 filled voxel
    ok &= same_hits and fits
    print(f"Check {name}: same outline from both ends = {same_hits}, depths fit inside box = {fits}")
print(f"Closest depth per map (expect {GAP} or {GAP + 1}: the gap, +1 from rounding the box up to whole voxels):",
      [int(m[m != MISS].min()) for m in maps.values()])
print("ALL CHECKS PASS" if ok else "CHECK FAILED")

# ---------- 5. save ----------
out = folder / "depth_maps"
out.mkdir(exist_ok=True)
np.save(folder / "voxels.npy", vox)
for k, m in maps.items():
    np.save(out / f"{k}.npy", m)

summary = [f"id: {pid}", f"voxel_size_A: {VOXEL}", f"gap_voxels: {GAP}", f"miss_value: {MISS}",
           f"radii_A: {RADIUS}", f"n_atoms: {len(xyz)}", f"box_shape_xyz: {tuple(int(s) for s in shape)}",
           f"box_origin_A: {origin.tolist()}", f"filled_voxels: {int(vox.sum())}",
           "map_axes: x maps [y,z], y maps [x,z], z maps [x,y]; *_from_plus uses same pixel grid as *_from_minus"]
summary += [f"{k}: shape {m.shape}, hit rays {(m != MISS).sum()}, depth {m[m != MISS].min()}-{m.max()}"
            for k, m in maps.items()]
(folder / "depth_summary.txt").write_text("\n".join(summary) + "\n")

try:
    import matplotlib
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 2, figsize=(12, 13))
    labels = {"x": ("z", "y"), "y": ("x", "z"), "z": ("x", "y")}   # (horizontal, vertical); long x axis drawn horizontal
    for row, name in enumerate("xyz"):
        for col, side in enumerate(["minus", "plus"]):
            m = maps[f"{name}_{'from_' + side}"].astype(float)
            m[m == MISS] = np.nan                         # misses drawn white
            if name != "x": m = m.T                       # picture only: put x horizontal
            im = ax[row, col].imshow(m, origin="lower", cmap="viridis_r", interpolation="nearest")
            hx, vy = labels[name]
            ax[row, col].set(title=f"Looking along {name} from the {side} end  {m.shape}",
                             xlabel=f"{hx} (voxels)", ylabel=f"{vy} (voxels)")
            fig.colorbar(im, ax=ax[row, col], shrink=.8, label="empty voxels before protein")
    fig.suptitle(f"{pid}: 6 depth maps, {VOXEL} A voxels, gap {GAP}. Yellow = close, purple = far, white = miss")
    fig.tight_layout()
    fig.savefig(folder / "depth_maps.png", dpi=110)
    if "inline" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)
except ImportError:
    print("matplotlib not installed: picture skipped")

print(f"\nSaved in {folder}: voxels.npy, depth_summary.txt, depth_maps.png, depth_maps\\ (6 .npy)")
