"""
FAME CHECK, STEP 2: does the forest still find hits among EQUALLY famous genes?

Cut all genes into 5 fame bands by paper count (each band ~2,800 genes).
Inside a band, fame is roughly fixed, so fame can't help much.
If the forest still beats random (and beats paper count) inside the bands, it learned real biology.

Run in Jupyter (after fame step 1):
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_1b_fame_check/code/fame_step2_within_fame_bands.py"
"""
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA    = EXPERIMENTS / "shared" / "data"
RESULTS = EXPERIMENTS / "exp_1b_fame_check" / "results"

labels = pd.read_parquet(DATA / "y.parquet")["label"]
info   = pd.read_parquet(DATA / "gene_info.parquet").reindex(labels.index)
rf     = pd.read_csv(EXPERIMENTS / "exp_1_Random_Forest" / "results" / "rf_out_of_fold_scores.csv",
                     index_col="gene_id").reindex(labels.index)
papers = info["fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)

# 5 bands, least famous (1) to most famous (5). rank() first so ties don't break qcut.
band = pd.qcut(papers.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])

rows = []
for trained_on, hit_labels in [("absolute_yes", ["absolute_yes"]),
                               ("any_yes", ["absolute_yes", "yes"])]:
    is_hit = labels.isin(hit_labels)
    score = rf[f"score_trained_on_{trained_on}"]
    for b in [1, 2, 3, 4, 5]:
        m = band == b
        rows.append({
            "hits": trained_on,
            "fame_band": b,
            "papers_range": f"{papers[m].min():.0f}-{papers[m].max():.0f}",
            "genes": int(m.sum()),
            "hit_genes": int(is_hit[m].sum()),
            "AP_random": round(float(is_hit[m].mean()), 3),
            "AP_paper_count": round(float(average_precision_score(is_hit[m], papers[m])), 3),
            "AP_forest": round(float(average_precision_score(is_hit[m], score[m])), 3),
        })
out = pd.DataFrame(rows)
out["forest_vs_random"] = (out.AP_forest / out.AP_random).round(1)
print(out.to_string(index=False))

out.to_csv(RESULTS / "forest_within_fame_bands.csv", index=False)
print("\nSaved", RESULTS / "forest_within_fame_bands.csv")
