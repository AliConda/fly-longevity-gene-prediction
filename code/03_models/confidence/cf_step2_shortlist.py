"""
CONFIDENCE, STEP 2: add the conformal numbers to Augie's shortlist.

For each shortlisted gene it shows:
  p_hit       : share of ALL known longevity genes scoring no higher than this gene
  p_hit_band  : the same, but only against known longevity genes of similar fame (the fairer number)
  hit_like_at_90pct : p_hit_band > 0.10, i.e. at 90% confidence we cannot rule it out as a longevity gene

Run in Jupyter after step 1:
    %run "F:/Fly Longevity Gene Prediction/Experiments/confidence/code/cf_step2_shortlist.py"
"""
from pathlib import Path
import pandas as pd

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction") / "Experiments"
RESULTS = EXPERIMENTS / "confidence" / "results"

sl = pd.read_csv(EXPERIMENTS / "shortlist" / "results" / "shortlist_for_augie.csv", index_col=0)
cp = pd.read_csv(RESULTS / "conformal_p_values_all_genes.csv", index_col=0)
lit = pd.read_csv(EXPERIMENTS / "shortlist" / "data" / "literature_check.csv", index_col="gene_id")

out = sl[["status", "fame_band", "gene_symbol", "papers", "rank_among_unknown", "min_pct"]].join(
    cp[["p_hit", "p_hit_band", "hit_like_at_90pct"]]).join(lit[["status"]].rename(columns={"status": "literature"}))
out.to_csv(RESULTS / "shortlist_with_confidence.csv")

pd.set_option("display.width", 200)
for st in ["shortlist", "reserve"]:
    print(f"\n=== {st.upper()} ===")
    print(out[out.status == st].drop(columns="status").round(3).to_string())
print("\nSaved results\\shortlist_with_confidence.csv")
