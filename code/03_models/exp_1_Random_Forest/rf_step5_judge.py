"""
EXPERIMENT 1, STEP 5: judge the Random Forest scores from step 4, same rules as the baseline.

Run in Jupyter (after step 4):
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_1_Random_Forest/code/rf_step5_judge.py"

Adds rows to Experiments/results_table.csv and prints the whole table so you can compare.
"""
import importlib.util
from pathlib import Path
import pandas as pd

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA    = EXPERIMENTS / "shared" / "data"
RESULTS = EXPERIMENTS / "exp_1_Random_Forest" / "results"

_spec = importlib.util.spec_from_file_location("fly_eval", EXPERIMENTS / "shared" / "code" / "fly_eval.py")
fly_eval = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fly_eval)

oof = pd.read_csv(RESULTS / "rf_out_of_fold_scores.csv", index_col="gene_id")
labels, folds = oof["label"], oof["fold"]

# Judge each training version (each is judged on both hit definitions -> 4 rows).
for trained_on in ["absolute_yes", "any_yes"]:
    print(f"\n=== Random Forest trained on {trained_on} ===")
    fly_eval.evaluate(oof[f"score_trained_on_{trained_on}"], labels, folds,
                      experiment="exp_1_Random_Forest", trained_on=trained_on,
                      notes="500 trees, min_leaf 5, balanced_subsample, NaN->0")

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
