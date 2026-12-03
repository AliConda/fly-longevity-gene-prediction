"""
EXPERIMENT 2c: are the job tags secretly copied from the lifespan papers?

FlyBase GO tags each cite the paper they came from. If a gene got the tag
"response to starvation" FROM the same paper that measured its lifespan,
the tag is the answer leaking back in.

This script:
  1. Collects every PMID of a fly lifespan paper in our experiments table.
  2. Marks each FlyBase GO annotation that cites one of those papers.
  3. Rebuilds the GO job tags WITHOUT those annotations ("clean" tags).
  4. Shows which tags lose the most absolute_yes genes, and how many genes are affected.
  5. Saves X_clean_job.parquet (X with the clean job tags) for a retrain.

Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_2c_job_leak_check/code/job_leak_check.py"
"""
import gzip, sys
from collections import defaultdict
from pathlib import Path
import pandas as pd

PROJECT     = Path(r"F:\Fly Longevity Gene Prediction")
EXPERIMENTS = PROJECT / "Experiments"
DATA        = EXPERIMENTS / "shared" / "data"
FB          = PROJECT / "data" / "raw" / "flybase"
RESULTS     = EXPERIMENTS / "exp_2c_job_leak_check" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
sys.setrecursionlimit(10000)

X      = pd.read_parquet(DATA / "X.parquet")
labels = pd.read_parquet(DATA / "y.parquet")["label"]
genes  = set(X.index)

# ---- 1. PMIDs of fly lifespan papers --------------------------------------
exp = pd.read_csv(PROJECT / "data" / "processed" / "all_experiments_plus_new_papers.csv",
                  usecols=["species", "pmid"], dtype=str)
fly = exp[exp.species.str.contains("melanogaster", na=False)]
life_pmids = {p.split(".")[0].strip() for p in fly.pmid.dropna()}
print(f"Fly lifespan papers with a PMID: {len(life_pmids):,}")

# ---- 2. GO annotations, and which cite a lifespan paper ---------------------
gaf = pd.read_csv(FB / "gene_association.fb.gz", sep="\t", comment="!", header=None,
                  dtype=str, usecols=[1, 3, 4, 5, 6])
gaf.columns = ["gene_id", "qualifier", "go_id", "reference", "evidence"]
gaf = gaf[gaf.gene_id.isin(genes) & (gaf.evidence != "ND")]
gaf = gaf[~gaf.qualifier.fillna("").str.contains("NOT")]
refs = gaf.reference.fillna("").str.findall(r"PMID:(\d+)")
gaf["from_lifespan_paper"] = refs.apply(lambda ps: any(p in life_pmids for p in ps))

n_abs = (labels == "absolute_yes").sum()
abs_with = gaf[gaf.from_lifespan_paper].gene_id.map(labels).eq("absolute_yes")
print(f"GO annotations citing a lifespan paper: {gaf.from_lifespan_paper.sum():,} of {len(gaf):,}")
print(f"absolute_yes genes with at least one such annotation: "
      f"{gaf[gaf.from_lifespan_paper].loc[abs_with].gene_id.nunique()} of {n_abs}")
print(f"unknown genes with at least one such annotation: "
      f"{gaf[gaf.from_lifespan_paper & gaf.gene_id.map(labels).eq('unknown')].gene_id.nunique()}")

# ---- 3. Rebuild tags with and without those annotations ---------------------
# Same rule as the feature script: a tag also switches on all its parent tags.
parents = defaultdict(set)
with gzip.open(FB / "go-basic.obo.gz", "rt", encoding="utf-8") as f:
    cur = None
    for line in f:
        line = line.strip()
        if line.startswith("["): cur = None
        elif line.startswith("id: GO:"): cur = line[4:]
        elif cur and line.startswith("is_a: "): parents[cur].add(line.split()[1])
        elif cur and line.startswith("relationship: part_of "): parents[cur].add(line.split()[2])
_anc = {}
def ancestors(t):
    if t not in _anc:
        out = {t}
        for p in parents.get(t, ()):
            out |= ancestors(p)
        _anc[t] = out
    return _anc[t]

def tags_per_gene(rows):
    d = defaultdict(set)
    for g, t in zip(rows.gene_id, rows.go_id):
        d[g] |= ancestors(t)
    return d
clean_go = tags_per_gene(gaf[~gaf.from_lifespan_paper])
all_go   = tags_per_gene(gaf)            # used only to check we rebuild the original tags exactly

key = pd.read_csv(PROJECT / "data" / "features" / "features_job_tags_column_key.csv")
key = key[key.source_id.str.startswith("GO:", na=False)]
key["column"] = "job__" + key["column"]
key = key[key.column.isin(X.columns)]

X_clean = X.copy()
rows, mismatches = [], []
for col, go_id, name in zip(key.column, key.source_id, key.full_name):
    new = pd.Series([int(go_id in clean_go.get(g, ())) for g in X.index], index=X.index)
    old = X[col].astype(int)
    rebuilt = pd.Series([int(go_id in all_go.get(g, ())) for g in X.index], index=X.index)
    mismatches.append(int((rebuilt != old).sum()))
    lost = (old == 1) & (new == 0)
    X_clean[col] = new.astype(X[col].dtype)
    rows.append({"tag": col.replace("job__", ""),
                 "absolute_yes_before": int(old[labels == "absolute_yes"].sum()),
                 "absolute_yes_lost": int(lost[labels == "absolute_yes"].sum()),
                 "unknown_before": int(old[labels == "unknown"].sum()),
                 "unknown_lost": int(lost[labels == "unknown"].sum())})
tags = pd.DataFrame(rows)
tags["share_of_abs_yes_lost"] = (tags.absolute_yes_lost / tags.absolute_yes_before.clip(lower=1)).round(2)
tags = tags.sort_values("absolute_yes_lost", ascending=False)

# ---- 4. Show it ---------------------------------------------------------
print(f"\nCheck: rebuilding with ALL annotations differs from the original tags in {sum(mismatches):,} cells (should be ~0)")
print(f"\nGO job tags checked: {len(tags):,}")
print(f"Tags where at least one absolute_yes gene loses the tag: {(tags.absolute_yes_lost > 0).sum():,}")
cells_lost = int((X[key.column].astype(int) - X_clean[key.column].astype(int)).sum().sum())
print(f"Tag cells switched off in total: {cells_lost:,}")
print("\nTop 20 tags by absolute_yes genes that only had the tag because of a lifespan paper:")
print(tags.head(20).to_string(index=False))

# ---- 5. The 20 job tags XGBoost leans on most, with a verdict ----------------
# Verdict "cheat" = 20% or more of the absolute_yes genes carrying the tag only got it
# from a paper that also measured their lifespan.
imp = pd.read_csv(EXPERIMENTS / "exp_2_XGBOOST" / "results" / "xgb_feature_importance.csv", index_col=0)["mean_absolute_yes"]
top = imp[imp.index.str.startswith("job__") & imp.index.isin(X.columns)].head(20)
t = tags.set_index("tag")
rows = []
for col, v in top.items():
    tag = col.replace("job__", "")
    has = X[col].astype(int) == 1
    r = {"tag": tag.replace("takes_part_in_", "process: ").replace("does_", "activity: ").replace("_", " "),
         "importance": round(float(v), 4),
         "%_of_absolute_yes": round(100 * float(has[labels == "absolute_yes"].mean()), 1),
         "%_of_unknown": round(100 * float(has[labels == "unknown"].mean()), 1)}
    if tag in t.index:
        r["abs_yes_only_via_lifespan_paper"] = int(t.loc[tag, "absolute_yes_lost"])
        r["verdict"] = "CHEAT (from lifespan papers)" if t.loc[tag, "share_of_abs_yes_lost"] >= 0.2 else "fine (describes the job)"
    else:
        r["abs_yes_only_via_lifespan_paper"] = "-"
        r["verdict"] = "fine (UniProt keyword / summary column)"
    rows.append(r)
print("\nTop 20 job tags XGBoost uses most (trained on absolute_yes):")
print(pd.DataFrame(rows).to_string(index=False))

tags.to_csv(RESULTS / "job_tags_from_lifespan_papers.csv", index=False)
X_clean.to_parquet(DATA / "X_clean_job.parquet")
print("\nSaved", RESULTS / "job_tags_from_lifespan_papers.csv")
print("Saved", DATA / "X_clean_job.parquet  (X with job tags rebuilt without lifespan papers)")
