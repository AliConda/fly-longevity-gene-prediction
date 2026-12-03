"""
EXPERIMENT 2, STEP 3: define the XGBoost model. No training yet.

If needed first:   %pip install xgboost
Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_2_XGBOOST/code/xgb_step3_model.py"
"""
from pathlib import Path
import pandas as pd
import xgboost as xgb

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA = EXPERIMENTS / "shared" / "data"

# --- The model --------------------------------------------------------------
# Forest = 500 independent trees averaged.
# XGBoost = 500 small trees built one after another, each fixing the last ones' mistakes.
def make_model(n_hits, n_misses):
    return xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,            # each new tree only corrects a little: slower but steadier
        max_depth=4,                   # small trees
        min_child_weight=5,            # a leaf needs some weight behind it (like min_samples_leaf)
        subsample=0.8,                 # each tree sees a random 80% of genes
        colsample_bytree=0.3,          # each tree sees a random 30% of features
        scale_pos_weight=n_misses / n_hits,  # hits are rare: up-weight them (like class_weight)
        tree_method="hist",
        device="cuda",                 # your RTX 4090. Change to "cpu" if it complains.
        eval_metric="aucpr",
        random_state=42,
    )

# --- Empty cells: XGBoost handles NaN itself (learns which way to send them). No filling. ---
def prepare_X(X):
    return X

# --- What counts as a hit when TRAINING: identical to the Random Forest. ------
def make_training_target(labels, trained_on):
    if trained_on == "absolute_yes":
        keep = labels != "yes"                     # the 1,209 "yes" genes left out of training
        hit = labels == "absolute_yes"
    elif trained_on == "any_yes":
        keep = pd.Series(True, index=labels.index)
        hit = labels.isin(["absolute_yes", "yes"])
    else:
        raise ValueError(trained_on)
    return hit[keep].astype(int), keep

if __name__ == "__main__":
    labels = pd.read_parquet(DATA / "y.parquet")["label"]
    print("xgboost version:", xgb.__version__)
    for t in ["absolute_yes", "any_yes"]:
        y_train, keep = make_training_target(labels, t)
        n_hits, n_miss = int(y_train.sum()), int((y_train == 0).sum())
        print(f"trained_on={t:13s}: hits {n_hits:,} | misses {n_miss:,} | hit weight {n_miss/n_hits:.1f}x")
    print("\n", make_model(1, 1))
