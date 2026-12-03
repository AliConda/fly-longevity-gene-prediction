"""
STEP 2 (shared by every experiment): put genes into protein families, then cut
the genes into 5 folds so a whole family always sits in ONE fold.

Run in Jupyter (after step 1):
    %run "F:/Fly Longevity Gene Prediction/Experiments/shared/code/step2_family_split.py"

Saves shared/data/split.csv: gene_id, family_id, family_size, fold (0-4).
Every experiment reads this file, so they all use the identical split.
"""
from pathlib import Path
import pandas as pd
import networkx as nx
from sklearn.model_selection import StratifiedGroupKFold

PROJECT  = Path(r"F:\Fly Longevity Gene Prediction")   # copy in publication\python_code: points at the original folder
DATA     = PROJECT / "Experiments" / "shared" / "data"
PARALOGS = PROJECT / "data" / "raw" / "flybase" / "dmel_paralogs_fb_2026_03.tsv.gz"
MIN_SCORE = 2      # how many paralog-finding tools must agree two genes are related
N_FOLDS   = 5
SEED      = 42

y = pd.read_parquet(DATA / "y.parquet")["label"]
genes = set(y.index)

# 1. Paralog pairs from FlyBase: "gene A and gene B are related copies".
#    Last column = how many of FlyBase's tools agree (1 to ~15).
cols = ["gene_a", "sym_a", "arm_a", "loc_a", "strand_a",
        "gene_b", "sym_b", "arm_b", "loc_b", "strand_b", "score"]
pairs = pd.read_csv(PARALOGS, sep="\t", comment="#", header=None, names=cols)
pairs = pairs[(pairs.score >= MIN_SCORE) & pairs.gene_a.isin(genes) & pairs.gene_b.isin(genes)]
print("Paralog pairs used (score >=", MIN_SCORE, "):", len(pairs))

# 2. Family = everyone connected by a chain of paralog pairs.
#    A gene with no paralog is a family of one.
G = nx.Graph()
G.add_nodes_from(genes)
G.add_edges_from(zip(pairs.gene_a, pairs.gene_b))
family = {}
for fam_id, members in enumerate(sorted(nx.connected_components(G), key=len, reverse=True)):
    for g in members:
        family[g] = fam_id
family = pd.Series(family).reindex(y.index)
size = family.map(family.value_counts())

print("\nFamilies:", family.nunique(), "| genes alone (family of 1):", (size == 1).sum())
print("Biggest 5 families (genes):", family.value_counts().head().tolist())

# 3. Cut into 5 folds. Whole families stay together.
#    "Stratified" = try to give each fold a similar share of each label.
cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
fold = pd.Series(-1, index=y.index)
for k, (_, test_idx) in enumerate(cv.split(y.index, y, groups=family)):
    fold.iloc[test_idx] = k

split = pd.DataFrame({"family_id": family, "family_size": size, "fold": fold})
split.index.name = "gene_id"

# 4. Checks.
leaks = split.groupby("family_id").fold.nunique().gt(1).sum()
assert leaks == 0, "a family is split across folds!"
print("\nFamilies split across folds:", leaks, "(must be 0)")

print("\nGenes per fold, by label:")
print(pd.crosstab(split.fold, y, margins=True).to_string())

split.to_csv(DATA / "split.csv")
print("\nSaved", DATA / "split.csv")
