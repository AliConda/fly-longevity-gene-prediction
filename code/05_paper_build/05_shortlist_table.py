"""Step 5. Shortlist table (Table 7) and check of the conformal calibration on known strong positives.
Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/05_shortlist_table.py"
"""
import numpy as np, pandas as pd
from common import EXP, PUB
T = PUB / "tables"
s = pd.read_csv(EXP / "confidence/results/shortlist_with_confidence.csv")
lines = pd.read_csv(EXP / "shortlist/results/fly_lines.csv").set_index("gene_symbol")
lit = pd.read_csv(EXP / "shortlist/data/literature_check.csv").set_index("gene_symbol")
sl = s[s.status == "shortlist"].copy()
prior = {"not_tested": "none found", "relative_tested": "fly paralogue tested", "relative_in_other_species": "worm orthologue tested"}
sl["prior_evidence"] = sl.literature.map(prior)
sl["note"] = sl.gene_symbol.map(lit["note"])
sl["RNAi_lines"] = sl.gene_symbol.map(lines.RNAi); sl["overexpression_lines"] = sl.gene_symbol.map(lines.overexpression)
out = sl[["gene_symbol", "gene_id", "fame_band", "papers", "rank_among_unknown", "min_pct", "p_hit_band", "prior_evidence", "RNAi_lines", "overexpression_lines", "note"]]
out.to_csv(T / "Table7_shortlist.csv", index=False); print(out.drop(columns="note").to_string(index=False))
print("reserves:", s[s.status != "shortlist"].groupby("fame_band").gene_symbol.apply(list).to_dict())
print("all have RNAi:", (out.RNAi_lines > 0).all(), " with overexpression line:", int((out.overexpression_lines > 0).sum()))

# calibration of the within-band conformal p-value on the known strong positives (each fold against the other folds)
r = pd.read_csv(EXP / "shortlist/results/all_genes_ranked.csv")
hits = r[r.label == "absolute_yes"]
p = []
for _, g in hits.iterrows():
    cal = hits[(hits.fold != g.fold) & (hits.fame_band == g.fame_band)]
    p.append((1 + (cal.avg_pct <= g.avg_pct).sum()) / (len(cal) + 1))
p = np.array(p)
cal = pd.DataFrame([dict(alpha=a, observed_share_p_le_alpha=float((p <= a).mean())) for a in (0.05, 0.10, 0.20)])
cal.to_csv(T / "conformal_calibration_check.csv", index=False); print(cal)
c = pd.read_csv(EXP / "confidence/results/conformal_p_values_all_genes.csv")
u = c[c.label == "unknown"]; print("unknown hit-like at 90%:", int(u.hit_like_at_90pct.sum()), "of", len(u))

# best human orthologue(s) for each candidate (Alliance of Genome Resources combined orthology; IsBestScore = Yes)
from common import ROOT
o = pd.read_csv(ROOT / "data/raw/alliance/ORTHOLOGY-ALLIANCE_COMBINED.tsv.gz", sep="\t", comment="#",
                usecols=["Gene1ID", "Gene1SpeciesTaxonID", "Gene2Symbol", "Gene2SpeciesTaxonID", "AlgorithmsMatch", "OutOfAlgorithms", "IsBestScore"])
o = o[(o.Gene1SpeciesTaxonID == "NCBITaxon:7227") & (o.Gene2SpeciesTaxonID == "NCBITaxon:9606")]
o["gene_id"] = o.Gene1ID.str.replace("FB:", "", regex=False)
best = o[(o.IsBestScore == "Yes") & o.gene_id.isin(out.gene_id)]
hum = best.groupby("gene_id").apply(lambda d: ", ".join(f"{r.Gene2Symbol} ({r.AlgorithmsMatch}/{r.OutOfAlgorithms})" for r in d.sort_values("AlgorithmsMatch", ascending=False).itertuples()))
out = out.assign(human_orthologue=out.gene_id.map(hum).fillna("none"))
out.to_csv(T / "Table7_shortlist.csv", index=False)
print(out[["gene_symbol", "human_orthologue"]].to_string(index=False))
