"""Build Big_dady.parquet: one row per fly protein-coding gene (13,986 genes),
labels + all 7 feature groups as columns. Reads the CSVs, never changes them.

Column names = <group>__<original name>. gene_id and gene_symbol are unprefixed.
Groups: label, protein_ai, job, location, friends, body_map, cousins,
fame_BIAS_CHECK_ONLY (never feed fame to the model).
Also adds has__protein_ai = False for the 12 genes with no protein.
Whole-number columns are stored as small ints (int8/int16/int32) to save space.

Run in Jupyter:  %run "data/scripts/13_build_big_dady.py"
Needs pyarrow:   pip install pyarrow   (conda env Nvidia_CUDML)
"""
import os, sys
import numpy as np
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else r"F:\Fly Longevity Gene Prediction\data"   # copy in publication\python_code: points at the original folder
feat = os.path.join(root, "features")
proc = os.path.join(root, "processed")

lab = pd.read_csv(os.path.join(proc, "fly_gene_labels.csv"))
lab = lab[lab["protein_coding"]].drop(columns=["protein_coding"]).reset_index(drop=True)
assert lab["gene_id"].is_unique
big = lab.rename(columns={c: f"label__{c}" for c in lab.columns if c not in ("gene_id", "gene_symbol")})

groups = [
    ("protein_ai", "features_protein_ai.csv"),
    ("job", "features_job_tags.csv.gz"),
    ("location", "features_location.csv"),
    ("friends", "features_friends.csv"),
    ("body_map", "features_body_map.csv"),
    ("cousins", "features_cousins.csv"),
    ("fame_BIAS_CHECK_ONLY", "features_fame.csv"),
]
for name, fn in groups:
    d = pd.read_csv(os.path.join(feat, fn))
    d = d.drop(columns=[c for c in ["gene_symbol"] if c in d.columns])
    assert d["gene_id"].is_unique, fn
    if name == "protein_ai":
        num = d.columns.drop("gene_id")
        d[num] = d[num].astype(np.float32)
    d = d.rename(columns={c: f"{name}__{c}" for c in d.columns if c != "gene_id"})
    for c in d.select_dtypes("int64").columns:
        d[c] = pd.to_numeric(d[c], downcast="integer")
    cols = [c for c in d.columns if c != "gene_id"]
    big = big.merge(d, on="gene_id", how="left").copy()
    no_row = big[cols[0]].isna() & big[cols].isna().all(axis=1)
    no_info = (big[cols].fillna(0) == 0).all(axis=1)
    if name == "protein_ai":
        big["has__protein_ai"] = ~no_row
    print(f"{name:22s} {len(cols):5d} columns | genes with no row: {no_row.sum():5d} | "
          f"genes all zero/empty: {no_info.sum():5d}")

assert len(big) == len(lab)
out = os.path.join(proc, "Big_dady.parquet")
big.to_parquet(out, index=False, compression="zstd")
print(f"\nBig_dady: {big.shape[0]} genes (rows) x {big.shape[1]} columns, "
      f"{os.path.getsize(out)/1e6:.1f} MB -> {out}")
