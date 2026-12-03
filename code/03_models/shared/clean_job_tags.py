"""
Shared helper: rebuild the GO job tags WITHOUT annotations that cite a fly lifespan paper.
(Why: see exp_2c_job_leak_check. A tag copied from the lifespan paper itself is the answer leaking in.)
Called by shared step 1, so every experiment gets clean job tags automatically.
"""
import gzip, sys
from collections import defaultdict
from pathlib import Path
import pandas as pd

def clean_job_tags(X, project):
    project = Path(project)
    fb = project / "data" / "raw" / "flybase"
    sys.setrecursionlimit(10000)

    # PMIDs of the fly lifespan papers in our experiments table
    exp = pd.read_csv(project / "data" / "processed" / "all_experiments_plus_new_papers.csv",
                      usecols=["species", "pmid"], dtype=str)
    fly = exp[exp.species.str.contains("melanogaster", na=False)]
    life_pmids = {p.split(".")[0].strip() for p in fly.pmid.dropna()}

    # FlyBase GO annotations, minus the ones citing a lifespan paper
    gaf = pd.read_csv(fb / "gene_association.fb.gz", sep="\t", comment="!", header=None,
                      dtype=str, usecols=[1, 3, 4, 5, 6])
    gaf.columns = ["gene_id", "qualifier", "go_id", "reference", "evidence"]
    gaf = gaf[gaf.gene_id.isin(set(X.index)) & (gaf.evidence != "ND")]
    gaf = gaf[~gaf.qualifier.fillna("").str.contains("NOT")]
    from_life = gaf.reference.fillna("").str.findall(r"PMID:(\d+)").apply(
        lambda ps: any(p in life_pmids for p in ps))
    gaf = gaf[~from_life]

    # a tag also switches on all its parent tags (same rule as the original feature script)
    parents = defaultdict(set)
    with gzip.open(fb / "go-basic.obo.gz", "rt", encoding="utf-8") as f:
        cur = None
        for line in f:
            line = line.strip()
            if line.startswith("["): cur = None
            elif line.startswith("id: GO:"): cur = line[4:]
            elif cur and line.startswith("is_a: "): parents[cur].add(line.split()[1])
            elif cur and line.startswith("relationship: part_of "): parents[cur].add(line.split()[2])
    anc = {}
    def ancestors(t):
        if t not in anc:
            out = {t}
            for p in parents.get(t, ()):
                out |= ancestors(p)
            anc[t] = out
        return anc[t]
    gene_go = defaultdict(set)
    for g, t in zip(gaf.gene_id, gaf.go_id):
        gene_go[g] |= ancestors(t)

    key = pd.read_csv(project / "data" / "features" / "features_job_tags_column_key.csv")
    key = key[key.source_id.str.startswith("GO:", na=False)]
    key["column"] = "job__" + key["column"]
    key = key[key.column.isin(X.columns)]

    X = X.copy()
    before = int(X[key.column].astype(int).sum().sum())
    for col, go_id in zip(key.column, key.source_id):
        X[col] = pd.Series([int(go_id in gene_go.get(g, ())) for g in X.index],
                           index=X.index).astype(X[col].dtype)
    after = int(X[key.column].astype(int).sum().sum())
    print(f"Job tags cleaned: {len(life_pmids):,} lifespan papers removed as sources, "
          f"{before - after:,} tag cells switched off")
    return X
