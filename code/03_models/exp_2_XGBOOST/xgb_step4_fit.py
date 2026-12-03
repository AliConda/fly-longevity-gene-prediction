"""
EXPERIMENT 2, STEP 4: train XGBoost fold by fold. Same loop as the Random Forest step 4.

For each of the 5 folds: train on the other 4 folds, score the genes in this fold.
So every gene gets a score from a model that NEVER saw it (or its family).
Done twice: trained_on = absolute_yes, and trained_on = any_yes.

Run in Jupyter (after step 3):
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_2_XGBOOST/code/xgb_step4_fit.py"

Saves results/xgb_out_of_fold_scores.csv and results/xgb_feature_importance.csv
"""
import importlib.util, time
from pathlib import Path
import pandas as pd

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA    = EXPERIMENTS / "shared" / "data"
HERE    = EXPERIMENTS / "exp_2_XGBOOST"
RESULTS = HERE / "results"

# Load step 3 (model + helpers) fresh from its file.
_spec = importlib.util.spec_from_file_location("xgb_step3", HERE / "code" / "xgb_step3_model.py")
step3 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(step3)

X = step3.prepare_X(pd.read_parquet(DATA / "X.parquet"))
labels = pd.read_parquet(DATA / "y.parquet")["label"]
folds = pd.read_csv(DATA / "split.csv", index_col="gene_id")["fold"].reindex(labels.index)

scores = pd.DataFrame(index=labels.index)        # one column per training version
importance = pd.DataFrame(index=X.columns)

for trained_on in ["absolute_yes", "any_yes"]:
    y_all, keep = step3.make_training_target(labels, trained_on)
    col = f"score_trained_on_{trained_on}"
    scores[col] = float("nan")
    for k in range(5):
        t0 = time.time()
        train = keep & (folds != k)                # 4 folds, minus genes left out of training
        test  = folds == k                         # this fold: ALL genes get scored
        y_train = y_all.reindex(X.index[train])    # 1 = hit, 0 = miss
        model = step3.make_model(n_hits=int(y_train.sum()), n_misses=int((y_train == 0).sum()))
        model.fit(X[train], y_train)
        scores.loc[test, col] = model.predict_proba(X[test])[:, 1]   # chance of "hit"
        importance[f"{trained_on}_fold{k}"] = model.feature_importances_
        print(f"{trained_on:13s} fold {k}: trained on {train.sum():,} genes "
              f"({y_train.sum()} hits), scored {test.sum():,} genes, {time.time()-t0:.0f}s")

assert scores.notna().all().all(), "some gene never got a score"
scores = scores.join(labels).join(folds)
scores.to_csv(RESULTS / "xgb_out_of_fold_scores.csv")

# Which features did the trees lean on most (averaged over the 5 folds)?
for t in ["absolute_yes", "any_yes"]:
    importance[f"mean_{t}"] = importance.filter(like=f"{t}_fold").mean(axis=1)
importance = importance.sort_values("mean_absolute_yes", ascending=False)
importance.to_csv(RESULTS / "xgb_feature_importance.csv")

print("\nTop 15 features (trained on absolute_yes):")
print(importance["mean_absolute_yes"].head(15).round(4).to_string())
print("\nShare of importance per feature group (trained on absolute_yes):")
print(importance["mean_absolute_yes"].groupby(lambda c: c.split("__")[0]).sum()
      .sort_values(ascending=False).round(3).to_string())
print("\nSaved", RESULTS / "xgb_out_of_fold_scores.csv")
