"""
EXPERIMENT 0: BASELINE. No machine learning. The bar every model must beat.

Rule: score = in how many of worm, mouse, yeast does this gene's cousin change lifespan (0 to 3).
A rule has nothing to learn, so steps 3 (model) and 4 (fit) are just "write the rule".
We still judge it fold by fold, exactly like the ML models will be.

Run in Jupyter (after steps 1 and 2):
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_0_baseline/code/baseline.py"
"""
import importlib.util
from pathlib import Path
import pandas as pd

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")

# Load the shared scoring file straight from its path (no import-path tricks).
_spec = importlib.util.spec_from_file_location("fly_eval", EXPERIMENTS / "shared" / "code" / "fly_eval.py")
fly_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fly_eval)
evaluate = fly_eval.evaluate

DATA = EXPERIMENTS / "shared" / "data"
RESULTS = EXPERIMENTS / "exp_0_baseline" / "results"

X = pd.read_parquet(DATA / "X.parquet")
labels = pd.read_parquet(DATA / "y.parquet")["label"]
folds = pd.read_csv(DATA / "split.csv", index_col="gene_id")["fold"].reindex(labels.index)

# Step 3+4: the rule.
cousin_cols = ["cousins__worm_cousin_changes_lifespan",
               "cousins__mouse_cousin_changes_lifespan",
               "cousins__yeast_cousin_changes_lifespan"]
scores = X[cousin_cols].sum(axis=1).astype(float)

print("Genes per baseline score (0 = no cousin changes lifespan, 3 = all three do):")
print(pd.crosstab(scores.rename("baseline_score"), labels).to_string(), "\n")

# Step 5: judge it.
evaluate(scores, labels, folds, experiment="exp_0_baseline",
         trained_on="nothing (rule)", notes="sum of worm/mouse/yeast cousin changes lifespan")

scores.rename("score").to_frame().join(labels).sort_values("score", ascending=False) \
      .to_csv(RESULTS / "baseline_scores.csv")
print("Saved per-gene scores to", RESULTS / "baseline_scores.csv")
