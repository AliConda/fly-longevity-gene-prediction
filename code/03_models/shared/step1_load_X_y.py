"""
STEP 1 (shared by every experiment): load Big_dady, build X and y, save them.

Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/shared/code/step1_load_X_y.py"

Afterwards X, y and gene_info stay in your notebook so you can poke at them.
"""
import importlib.util
from pathlib import Path
import pandas as pd

PROJECT = Path(r"F:\Fly Longevity Gene Prediction")   # copy in publication\python_code: points at the original folder
BIG     = PROJECT / "data" / "processed" / "Big_dady.parquet"
OUT     = PROJECT / "Experiments" / "shared" / "data"
OUT.mkdir(parents=True, exist_ok=True)

# 1. Load. One row = one gene.
df = pd.read_parquet(BIG)
print("Big_dady:", df.shape[0], "genes x", df.shape[1], "columns")
df = df.set_index("gene_id")   # gene_id becomes the row name, not a feature

# 2. y = the label of each gene (text for now: absolute_yes / yes / no / unknown).
y = df["label__label"]

# 3. Columns that must NOT go into X.
label_cols = [c for c in df.columns if c.startswith("label__")]                # the answers
fame_cols  = [c for c in df.columns if c.startswith("fame_BIAS_CHECK_ONLY__")]  # bias checks only
leak_cols  = [c for c in df.columns if c.startswith("friends__") and "_labelled_" in c]
# ^ "how many of my partners are already known longevity genes". Built from the labels,
#   so they leak the answer. We rebuild them inside each fold later.
# GO tag "determination of adult lifespan" is given to a gene BECAUSE a lifespan experiment
# was done on it, so it is the answer in disguise (82 of 482 absolute_yes vs 20 of 12,282 unknown).
leak_cols += ["job__takes_part_in_determination_of_adult_lifespan"]
other_cols = ["gene_symbol", "body_map__busiest_tissue"]

drop = label_cols + fame_cols + leak_cols + other_cols
X = df.drop(columns=drop)
X["has__protein_ai"] = X["has__protein_ai"].astype(int)

# Rebuild GO job tags without annotations copied from the lifespan papers (see exp_2c_job_leak_check).
_spec = importlib.util.spec_from_file_location(
    "clean_job_tags", PROJECT / "Experiments" / "shared" / "code" / "clean_job_tags.py")
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
X = _mod.clean_job_tags(X, PROJECT)

# Keep the dropped info aside: needed for bias checks and the final shortlist.
gene_info = df[["gene_symbol"] + label_cols + fame_cols]

# 4. Sanity checks.
assert X.select_dtypes(exclude="number").shape[1] == 0, "X still has text columns"
assert X.index.equals(y.index)

print("\nDropped", len(drop), "columns:")
print("  labels:", len(label_cols), "| fame:", len(fame_cols),
      "| leaky:", len(leak_cols), "| other:", len(other_cols))
for c in leak_cols:
    print("     leaky ->", c)

print("\nX:", X.shape[0], "genes x", X.shape[1], "features")
print(X.columns.str.split("__").str[0].value_counts().to_string())

print("\ny (genes per label):")
print(y.value_counts().to_string())

print("\nEmpty cells in X (genes with a missing value, per feature group):")
miss = X.isna().any(axis=0)
print(X.loc[:, miss].isna().sum().groupby(lambda c: c.split("__")[0]).max().to_string())

# 5. Save so every experiment uses exactly the same X and y.
X.to_parquet(OUT / "X.parquet")
X.to_parquet(OUT / "X_clean_job.parquet")   # same thing, kept so exp_2d still runs
y.to_frame("label").to_parquet(OUT / "y.parquet")
gene_info.to_parquet(OUT / "gene_info.parquet")
print("\nSaved X.parquet, y.parquet, gene_info.parquet to", OUT)
