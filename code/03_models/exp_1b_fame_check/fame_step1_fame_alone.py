"""
FAME CHECK, STEP 1: is the forest just ranking famous genes?

Two simple tests:
  a) "Fame only" model: rank genes purely by how many papers mention them. Judge it like any model.
  b) How closely does the forest's score follow paper count? (rank correlation, 0 = unrelated, 1 = same order)

Run in Jupyter (after Random Forest step 4):
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_1b_fame_check/code/fame_step1_fame_alone.py"
"""
import importlib.util
from pathlib import Path
import pandas as pd

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA = EXPERIMENTS / "shared" / "data"

_spec = importlib.util.spec_from_file_location("fly_eval", EXPERIMENTS / "shared" / "code" / "fly_eval.py")
fly_eval = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fly_eval)

labels = pd.read_parquet(DATA / "y.parquet")["label"]
folds  = pd.read_csv(DATA / "split.csv", index_col="gene_id")["fold"].reindex(labels.index)
info   = pd.read_parquet(DATA / "gene_info.parquet").reindex(labels.index)
rf     = pd.read_csv(EXPERIMENTS / "exp_1_Random_Forest" / "results" / "rf_out_of_fold_scores.csv",
                     index_col="gene_id").reindex(labels.index)

papers = info["fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)

# a) Fame-only "model": score = number of papers. No learning at all.
print("=== a) Rank genes by paper count only ===")
fly_eval.evaluate(papers, labels, folds, experiment="exp_1b_fame_only",
                  trained_on="nothing (paper count)", notes="score = FlyBase papers mentioning gene")

# b) How much does the forest's score follow fame?
print("\n=== b) Rank correlation between forest score and fame (0 = unrelated, 1 = identical order) ===")
fame_cols = [c for c in info.columns if c.startswith("fame_BIAS_CHECK_ONLY__")]
corr = pd.DataFrame({
    t: [rf[f"score_trained_on_{t}"].corr(info[c].astype(float), method="spearman") for c in fame_cols]
    for t in ["absolute_yes", "any_yes"]
}, index=[c.replace("fame_BIAS_CHECK_ONLY__", "") for c in fame_cols])
print(corr.round(2).to_string())

# Papers per gene, by label: are the hits famous?
print("\nMedian papers per gene, by label:")
print(papers.groupby(labels).median().to_string())
