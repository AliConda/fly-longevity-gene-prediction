"""Step 2. Data tables for the manuscript: lifespan sources (Table 1), label counts and feature groups (Table 2).
Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/02_make_data_tables.py"
"""
import pandas as pd, pyarrow.parquet as pq
from common import ROOT, EXP, PUB
T = PUB / "tables"; T.mkdir(parents=True, exist_ok=True)
P = ROOT / "data" / "processed"

a = pd.read_csv(P / "all_experiments_plus_new_papers.csv", low_memory=False)
lab = pd.read_csv(P / "fly_gene_labels.csv"); lab = lab[lab.protein_coding.astype(str) == "True"]
fly = a[a.species == "Drosophila melanogaster"]
db = {"SynergyAge_2020", "GenAge_build21", "FlyBase_FB2026_03"}
in_db = set(fly[fly.source.isin(db)].fbgn.dropna())
nice = {"SynergyAge_2020": "SynergyAge (2020 release)", "GenAge_build21": "GenAge model organisms, Build 21", "FlyBase_FB2026_03": "FlyBase FB2026_03 allele phenotypes",
        "Parker2020_G3": "Parker et al. 2020", "Marques2026_eLife": "Marques et al. 2026", "Shen2009_Tower": "Shen et al. 2009", "Huang2020_Mackay": "Huang et al. 2020",
        "Copeland2009_CurrBiol": "Copeland et al. 2009", "Tsou2012_PLoSOne": "Tsou et al. 2012", "Magwire2010_PLoSGenet": "Magwire et al. 2010",
        "Paik2012_MAD": "Paik et al. 2012", "Ren2009_ExpGerontol": "Ren et al. 2009", "Nakayama2014_Aigaki": "Nakayama et al. 2014",
        "Durham2014_NatCommun": "Durham et al. 2014", "Murali2024_LancasterPhD": "Murali 2024 (PhD thesis)"}
tier = {"database": "database", "strong": "strong", "medium": "medium", "weak": "weak", "one_sex_only": "one sex"}
rows = []
for s, g in a.groupby("source"):
    f = g[g.species == "Drosophila melanogaster"]
    genes = set(f.fbgn.dropna())
    rows.append(dict(source=nice.get(s, s), source_code=s, records_all_species=len(g), fly_records=len(f), fly_genes=len(genes),
                     fly_genes_not_in_databases=len(genes - in_db) if s not in db else None, tier=tier[g.evidence_strength.iloc[0]]))
src = pd.DataFrame(rows).sort_values(["tier", "fly_records"], ascending=[True, False])
order = {"database": 0, "strong": 1, "medium": 2, "one sex": 3, "weak": 4}
src = src.sort_values(by=["tier", "fly_records"], key=lambda c: c.map(order) if c.name == "tier" else -c).reset_index(drop=True)
src.to_csv(T / "Table1_lifespan_sources.csv", index=False)
print(src.to_string(index=False))
print("total", len(a), "fly rows", len(fly), "fly genes", fly.fbgn.nunique(), "fly PMIDs", fly.pmid.nunique())

# label counts
l = lab.label.value_counts()
ay = lab[lab.label == "absolute_yes"].extended_by.value_counts()
u = lab[lab.label == "unknown"].tested.astype(str).value_counts()
lc = pd.DataFrame([
    dict(label="absolute_yes (strong positive)", genes=l["absolute_yes"], detail=f"extended by switching off {ay['switch off']}, on {ay['switch on']}, both {ay['both']}"),
    dict(label="yes (weaker positive: only shortened)", genes=l["yes"], detail=""),
    dict(label="no (tested negative)", genes=l["no"], detail=""),
    dict(label="unknown", genes=l["unknown"], detail=f"never tested {u['False']}, tested but unclear {u['True']}"),
    dict(label="total protein-coding genes", genes=len(lab), detail=f"positives blocked because effect only in weak/toxicity screens: {int(lab.effect_only_in_excluded_screens.astype(str).eq('True').sum())}")])
lc.to_csv(T / "label_counts.csv", index=False); print(lc.to_string(index=False))

# feature groups (column counts from the model input X; genes with data from X)
X = pd.read_parquet(EXP / "shared/data/X.parquet")
if "gene_id" in X.columns: X = X.set_index("gene_id")
grp = X.columns.str.split("__").str[0]
names = {"job": "Functional annotation tags (GO, UniProt keywords), cleaned", "protein_ai": "Protein language-model embedding (ESM-2 650M)",
         "has": "Protein language-model embedding (ESM-2 650M)", "body_map": "Tissue and cell expression", "location": "Subcellular location",
         "cousins": "Orthologues in human, mouse, worm, yeast", "friends": "Interaction partners (STRING without text-mining, FlyBase)"}
fr = []
for g in ["job", "protein_ai", "body_map", "location", "cousins", "friends"]:
    cols = X.columns[(grp == g) | ((grp == "has") & (g == "protein_ai"))]
    sub = X[cols]
    if g == "protein_ai": has = X[[c for c in cols if c.startswith("has")]].iloc[:, 0] == 1   # has-protein flag
    else: has = (sub.fillna(0) != 0).any(axis=1)                                        # at least one non-zero value
    fr.append(dict(group=names[g], code=g, columns=len(cols), genes_with_data=int(has.sum())))
fr.append(dict(group="Total model input", code="", columns=X.shape[1], genes_with_data=len(X)))
fr = pd.DataFrame(fr); fr.to_csv(T / "Table2_feature_groups.csv", index=False); print(fr.to_string(index=False))
