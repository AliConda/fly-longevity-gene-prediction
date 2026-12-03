"""
EXPERIMENT 2, STEP 5: judge the XGBoost scores from step 4, same rules as before,
plus the fame check (is it just picking famous genes?).

Run in Jupyter (after step 4):
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_2_XGBOOST/code/xgb_step5_judge.py"

Adds rows to Experiments/results_table.csv and prints the whole table so you can compare.
"""
import importlib.util
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA    = EXPERIMENTS / "shared" / "data"
RESULTS = EXPERIMENTS / "exp_2_XGBOOST" / "results"

_spec = importlib.util.spec_from_file_location("fly_eval", EXPERIMENTS / "shared" / "code" / "fly_eval.py")
fly_eval = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fly_eval)

oof = pd.read_csv(RESULTS / "xgb_out_of_fold_scores.csv", index_col="gene_id")
labels, folds = oof["label"], oof["fold"]

# Judge each training version (each is judged on both hit definitions -> 4 rows).
for trained_on in ["absolute_yes", "any_yes"]:
    print(f"\n=== XGBoost trained on {trained_on} ===")
    fly_eval.evaluate(oof[f"score_trained_on_{trained_on}"], labels, folds,
                      experiment="exp_2_XGBOOST", trained_on=trained_on,
                      notes="500 trees, depth 4, lr 0.05, colsample 0.3, scale_pos_weight, clean X")

# Everything so far, side by side.
table = pd.read_csv(fly_eval.RESULTS_TABLE)
print("\n=== results_table.csv (all experiments) ===")
print(table.drop(columns=["notes"]).to_string(index=False))

# A first peek: top 10 UNTESTED genes by the any_yes model. Not the shortlist yet.
info = pd.read_parquet(DATA / "gene_info.parquet")[["gene_symbol"]]
peek = (oof.join(info)[labels == "unknown"]
        .sort_values("score_trained_on_any_yes", ascending=False).head(10))
print("\nTop 10 untested genes (any_yes model), just a peek:")
print(peek[["gene_symbol", "score_trained_on_any_yes", "score_trained_on_absolute_yes"]].round(3).to_string())

# --- Fame check: same as exp_1b. Rank correlation with paper count, and AP inside 5 fame bands. ---
papers = pd.read_parquet(DATA / "gene_info.parquet").reindex(oof.index)["fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)
print("\nRank correlation of XGBoost score with paper count (0 = unrelated, 1 = same order):")
for t in ["absolute_yes", "any_yes"]:
    print(f"  trained on {t:13s}: {oof[f'score_trained_on_{t}'].corr(papers, method='spearman'):.2f}")

band = pd.qcut(papers.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
is_hit = labels == "absolute_yes"
score = oof["score_trained_on_absolute_yes"]
rows = []
for b in [1, 2, 3, 4, 5]:
    m = band == b
    rows.append({"fame_band": b, "papers_range": f"{papers[m].min():.0f}-{papers[m].max():.0f}",
                 "hit_genes": int(is_hit[m].sum()),
                 "AP_random": round(float(is_hit[m].mean()), 3),
                 "AP_paper_count": round(float(average_precision_score(is_hit[m], papers[m])), 3),
                 "AP_xgboost": round(float(average_precision_score(is_hit[m], score[m])), 3)})
bands = pd.DataFrame(rows)
print("\nInside fame bands (hits = absolute_yes, model trained on absolute_yes):")
print(bands.to_string(index=False))
bands.to_csv(RESULTS / "xgb_within_fame_bands.csv", index=False)
