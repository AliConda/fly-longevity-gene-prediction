"""
SHORTLIST, STEP 1: combine the three tuned models into one ranking of every gene.

Models: tuned XGBoost (exp_2e), tuned linear SVM (exp_3c), branched deep network (exp_4).
We use their OUT-OF-FOLD scores: every gene was scored by models that never saw it in training.
That matters for unknown genes too: in the fold where a gene was scored, it was not one of the
"negatives" the model was taught to push down.

How the three are combined:
  1. Inside each test fold, turn each model's score into a percentile (0 = bottom, 1 = top of that fold).
  2. Average the three percentiles -> avg_pct. Also keep the lowest of the three (min_pct):
     a high min_pct means ALL three models rank the gene high.

Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/shortlist/code/sl_step1_rank.py"
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction") / "Experiments"
DATA    = EXPERIMENTS / "shared" / "data"
RESULTS = EXPERIMENTS / "shortlist" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

MODELS = {
    "xgb":     (EXPERIMENTS / "exp_2e_XGB_tuning" / "results" / "xgb_tuned_out_of_fold_scores.csv", "score_xgb_tuned"),
    "svm":     (EXPERIMENTS / "exp_3_SVM" / "results" / "svm_tuned_ext_out_of_fold_scores.csv", "score_linear_tuned"),
    "network": (EXPERIMENTS / "exp_4_Deep_learning" / "results" / "dl_branched_out_of_fold_scores.csv", "score_branched"),
}

X      = pd.read_parquet(DATA / "X.parquet")
labels = pd.read_parquet(DATA / "y.parquet")["label"].reindex(X.index)
split  = pd.read_csv(DATA / "split.csv", index_col="gene_id").reindex(X.index)
info   = pd.read_parquet(DATA / "gene_info.parquet").reindex(X.index)
# use the fold each gene was actually scored in (stored with the model scores)
fold   = pd.read_csv(MODELS["xgb"][0], index_col=0)["fold"].reindex(X.index)

# 1-2. percentile inside each fold, then average
pct = pd.DataFrame(index=X.index)
for name, (path, col) in MODELS.items():
    s = pd.read_csv(path, index_col=0)[col].reindex(X.index)
    pct[f"pct_{name}"] = s.groupby(fold).rank(pct=True)
pct["avg_pct"] = pct[[f"pct_{m}" for m in MODELS]].mean(axis=1)
pct["min_pct"] = pct[[f"pct_{m}" for m in MODELS]].min(axis=1)

# sanity check: the combined score should find known hits about as well as in report 14 (AP ~0.20)
is_hit = labels == "absolute_yes"
aps = [average_precision_score(is_hit[fold == k], pct["avg_pct"][fold == k]) for k in range(5)]
print(f"Combined ranking, AP for absolute_yes per fold: {np.round(aps, 3)}  mean {np.mean(aps):.3f} (random 0.034)")

# 3. everything Augie / we need to judge a candidate
papers = info["fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)
table = pd.DataFrame({
    "gene_symbol": info["gene_symbol"],
    "label": labels,
    "fold": fold,
    "family_id": split["family_id"],
    "family_size": split["family_size"],
    "papers": papers,
    "fame_band": pd.qcut(papers.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int),
}).join(pct)
# warning flags
table["in_a_screen_without_clear_effect"] = (info["label__n_experiments"] > 0) | info["label__effect_only_in_excluded_screens"]
for sp in ["worm", "yeast", "mouse"]:
    table[f"{sp}_cousin_changes_lifespan"] = X[f"cousins__{sp}_cousin_changes_lifespan"]
table["human_cousin_linked_to_disease"] = X["cousins__human_cousins_linked_to_disease"]

table = table.sort_values("avg_pct", ascending=False)
table.to_csv(RESULTS / "all_genes_ranked.csv")
unknown = table[table["label"] == "unknown"].copy()
unknown.insert(0, "rank_among_unknown", np.arange(1, len(unknown) + 1))
unknown.to_csv(RESULTS / "unknown_genes_ranked.csv")

print(f"\n{len(unknown):,} unknown genes ranked. Top 20 overall (not yet the shortlist):")
show = ["rank_among_unknown", "gene_symbol", "papers", "fame_band", "avg_pct", "min_pct",
        "pct_xgb", "pct_svm", "pct_network"]
print(unknown[show].head(20).round(3).to_string())
print("\nUnknown genes per fame band among the top 200:")
print(unknown.head(200)["fame_band"].value_counts().sort_index().to_string())
print("\nSaved results\\all_genes_ranked.csv and results\\unknown_genes_ranked.csv")
