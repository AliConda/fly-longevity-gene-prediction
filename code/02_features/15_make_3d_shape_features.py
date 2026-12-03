r"""
3D SHAPE, STEP 2: turn each AlphaFold 3D model into a handful of shape numbers (one row per gene).

What is in an AlphaFold file: for every amino acid (residue), the 3D position of its atoms, plus
AlphaFold's own confidence for that residue, called pLDDT (0-100). pLDDT below ~50 usually means
the region is floppy/disordered in the real protein (no fixed shape), not just "a bad prediction".

We use one point per residue (its central carbon atom, "CA") and compute, per protein:
  confidence / disorder
    3d__plddt_mean, 3d__frac_very_high (pLDDT>90), 3d__frac_disordered (pLDDT<50),
    3d__longest_disordered_run (share of the protein in its longest floppy stretch)
  overall shape (only the confidently placed residues, pLDDT>=70, so floppy tails don't distort it)
    3d__radius_of_gyration, 3d__compactness (radius / expected radius for that size),
    3d__elongation (longest axis / shortest axis: long-and-thin vs ball),
    3d__asphericity (0 = sphere, 1 = rod)
  packing
    3d__contacts_per_residue (neighbours within 8 Angstrom), 3d__frac_buried (residues deep inside),
    3d__frac_exposed (residues on the surface), 3d__contact_order (are contacts local or long-range)
  building blocks (rough, from CA geometry)
    3d__frac_helix, 3d__frac_strand, 3d__n_folded_blocks (confident stretches of 40+ residues
    separated by floppy linkers; roughly the number of domains)
Pockets (binding cavities) need a separate tool (fpocket) that does not run easily on Windows,
so they are left for later.

Which protein per gene: every UniProt protein linked to the gene in any of 3 sources (UniProt reference
proteome, full UniProt download, FlyBase gene->UniProt table), keeping only those AlphaFold modelled;
then reviewed entry first, then the longest. (Version 2, 2026-11-29: version 1 used only the first
source and missed ~1,350 genes that do have a model.)

Run in Jupyter after step 1 (about 10-20 minutes, reads the archive without unpacking it):
    %run "F:/Fly Longevity Gene Prediction/data/scripts/15_make_3d_shape_features.py"
"""
import gzip, io, json, re, tarfile, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"F:\Fly Longevity Gene Prediction")
AF_DIR = ROOT / "data" / "raw" / "alphafold"
PROTEOME = ROOT / "data" / "raw" / "uniprot" / "fly_proteome_UP000000803.tsv"
EBI_PAGES = ROOT / "data" / "raw" / "uniprot" / "ebi_proteins_api_pages"
FLYBASE_UNIPROT = ROOT / "data" / "raw" / "flybase" / "fbgn_NAseq_Uniprot_fb_2026_03.tsv.gz"
OUT = ROOT / "data" / "features" / "features_3d_shape.csv"


def read_ca(text):
    """CA coordinates and pLDDT (B-factor column) from PDB text, or from mmCIF text."""
    xyz, b = [], []
    if not text.lstrip().startswith("data_"):              # PDB format
        for line in text.splitlines():
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                b.append(float(line[60:66]))
    else:                                       # mmCIF
        cols, rows, in_atoms = [], [], False
        for line in text.splitlines():
            if line.startswith("_atom_site."):
                cols.append(line.split(".", 1)[1].strip()); in_atoms = True; continue
            if in_atoms and (line.startswith("ATOM") or line.startswith("HETATM")):
                rows.append(line.split())
            elif in_atoms and rows and (line.startswith("#") or line.startswith("loop_")):
                break
        c = {n: i for i, n in enumerate(cols)}
        for r in rows:
            if r[c["label_atom_id"]] == "CA":
                xyz.append((float(r[c["Cartn_x"]]), float(r[c["Cartn_y"]]), float(r[c["Cartn_z"]])))
                b.append(float(r[c["B_iso_or_equiv"]]))
    return np.array(xyz), np.array(b)


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def shape_features(xyz, plddt):
    n = len(xyz)
    f = {"3d__n_residues": n,
         "3d__plddt_mean": plddt.mean(),
         "3d__frac_very_high": (plddt > 90).mean(),
         "3d__frac_disordered": (plddt < 50).mean(),
         "3d__longest_disordered_run": longest_run(plddt < 50) / n}
    # building blocks: confident stretches (>=40 residues) separated by floppy linkers
    conf = plddt >= 70
    runs, cur = [], 0
    for m in conf:
        if m: cur += 1
        else:
            if cur: runs.append(cur)
            cur = 0
    if cur: runs.append(cur)
    f["3d__n_folded_blocks"] = sum(r >= 40 for r in runs)
    # secondary structure from CA spacing (helix: i..i+3 ~5.0-5.6 A; strand: i..i+2 > 6.2 A)
    if n >= 5:
        d3 = np.linalg.norm(xyz[3:] - xyz[:-3], axis=1)
        d2 = np.linalg.norm(xyz[2:] - xyz[:-2], axis=1)
        helix = np.zeros(n, bool); helix[:-3] |= (d3 > 4.6) & (d3 < 5.8)
        strand = np.zeros(n, bool); strand[:-2] |= d2 > 6.2
        strand &= ~helix
        f["3d__frac_helix"] = (helix & conf).mean()
        f["3d__frac_strand"] = (strand & conf).mean()
    # shape and packing on confident residues only
    P = xyz[conf]
    m = len(P)
    if m >= 20:
        c = P - P.mean(0)
        G = c.T @ c / m                                  # gyration tensor
        ev = np.sort(np.linalg.eigvalsh(G))[::-1]        # l1 >= l2 >= l3
        rg = np.sqrt(ev.sum())
        f["3d__radius_of_gyration"] = rg
        f["3d__compactness"] = rg / (2.2 * m ** 0.38)    # ~1 for a typical folded protein of that size
        f["3d__elongation"] = np.sqrt(ev[0] / max(ev[2], 1e-6))
        f["3d__asphericity"] = ((ev[0] - ev[1]) ** 2 + (ev[1] - ev[2]) ** 2 + (ev[0] - ev[2]) ** 2) / (2 * ev.sum() ** 2)
        idx = np.where(conf)[0]
        cnt8 = np.zeros(m); cnt10 = np.zeros(m); co_sum = 0.0; co_n = 0
        for s in range(0, m, 512):                       # in chunks to keep memory small
            D = np.linalg.norm(P[s:s + 512, None, :] - P[None, :, :], axis=2)
            sep = np.abs(idx[s:s + 512, None] - idx[None, :])
            close8 = (D < 8) & (sep > 2)
            cnt8[s:s + 512] = close8.sum(1)
            cnt10[s:s + 512] = ((D < 10) & (sep > 0)).sum(1)
            co_sum += sep[close8].sum(); co_n += close8.sum()
        f["3d__contacts_per_residue"] = cnt8.mean()
        f["3d__frac_buried"] = (cnt10 >= 20).mean()
        f["3d__frac_exposed"] = (cnt10 <= 10).mean()
        f["3d__contact_order"] = co_sum / max(co_n, 1) / n
    return f


# ---- 1. the archive ----
tars = sorted(AF_DIR.glob("UP000000803_7227_DROME*.tar"))
if not tars:
    raise SystemExit("No AlphaFold archive in data\\raw\\alphafold - run step 1 (14_download_alphafold.py) first.")
tar_path = tars[-1]
print("Reading", tar_path.name)

# ---- 2. every UniProt protein each gene could have (3 sources, all already in data\raw) ----
#   a) UniProt fly reference proteome (the file the protein AI features use)
#   b) the full UniProt download in data\raw\uniprot\ebi_proteins_api_pages (the protein AI top-up)
#   c) FlyBase's own gene -> UniProt table (fbgn_NAseq_Uniprot); isoform suffixes like -2 are dropped
cand = []
up = pd.read_csv(PROTEOME, sep="\t")
up.columns = ["accession", "reviewed", "flybase", "gene_symbol", "length", "sequence"]
for fb, acc, rev, ln in zip(up["flybase"].fillna(""), up["accession"], up["reviewed"], up["length"]):
    for g in fb.split(";"):
        if g.strip().startswith("FBgn"):
            cand.append((g.strip(), acc, int(rev == "reviewed"), int(ln), "uniprot_proteome"))
for p in sorted(EBI_PAGES.glob("*.json.gz")):
    for e in json.loads(gzip.decompress(p.read_bytes())):
        ln = len(e.get("sequence", {}).get("sequence", ""))
        rev = int(e.get("info", {}).get("type") == "Swiss-Prot")
        for x in e.get("dbReferences", []):
            if x.get("type") == "FlyBase":
                cand.append((x["id"], e["accession"], rev, ln, "uniprot_full"))
with gzip.open(FLYBASE_UNIPROT, "rt", encoding="utf-8") as fh:
    for line in fh:
        q = line.rstrip("\n").split("\t")
        if line.startswith("#") or len(q) < 6 or not q[5]:
            continue
        for acc in q[5].split(","):
            cand.append((q[2], acc.strip().split("-")[0], 0, 0, "flybase"))
cand = pd.DataFrame(cand, columns=["gene_id", "accession", "is_reviewed", "length", "source"])
# same protein listed by several sources: keep its best known reviewed flag and length
cand = (cand.groupby(["gene_id", "accession"], as_index=False)
            .agg(is_reviewed=("is_reviewed", "max"), length=("length", "max"), source=("source", "first")))
print(f"{cand['gene_id'].nunique():,} genes with at least one UniProt protein (any source)")

# ---- 3. which accessions have a model (first fragment F1 only; PDB preferred, else CIF) ----
t0 = time.time()
members = {}
with tarfile.open(tar_path) as tar:
    for mem in tar:
        mt = re.match(r"AF-([A-Z0-9]+)-F1-model_v\d+\.(pdb|cif)\.gz$", Path(mem.name).name)
        if mt and (mt.group(1) not in members or mt.group(2) == "pdb"):
            members[mt.group(1)] = mem
    print(f"{len(members):,} proteins with an AlphaFold model in the archive ({time.time()-t0:.0f}s)")
    cand = cand[cand["accession"].isin(members)]          # only proteins AlphaFold actually modelled
    pick = (cand.sort_values(["gene_id", "is_reviewed", "length"], ascending=[True, False, False])
              .drop_duplicates("gene_id"))
    print(f"{len(pick):,} genes get a structure")

    # ---- 4. features ----
    rows = []
    for i, (gid, acc) in enumerate(zip(pick["gene_id"], pick["accession"])):
        text = gzip.decompress(tar.extractfile(members[acc]).read()).decode("utf-8", "replace")
        xyz, pl = read_ca(text)
        if len(xyz) < 5:
            continue
        rows.append({"gene_id": gid, "3d__uniprot": acc, **shape_features(xyz, pl)})
        if (i + 1) % 1000 == 0:
            print(f"  {i+1:,} / {len(pick):,}  ({time.time()-t0:.0f}s)")

feat = pd.DataFrame(rows).set_index("gene_id").sort_index()
feat.to_csv(OUT)
print(f"\nSaved {OUT}: {feat.shape[0]:,} genes x {feat.shape[1]-1} shape numbers")
print(feat.drop(columns="3d__uniprot").describe().T[["mean", "50%", "min", "max"]].round(3).to_string())
