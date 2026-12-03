"""
EXPERIMENT 1, STEP 3: define the Random Forest and what it learns from. No training yet.

Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_1_Random_Forest/code/rf_step3_model.py"
"""
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA = EXPERIMENTS / "shared" / "data"

# --- The model --------------------------------------------------------------
def make_model():
    return RandomForestClassifier(
        n_estimators=500,                  # 500 trees, vote averaged
        max_features="sqrt",               # each split looks at ~52 random features of 2,692
        min_samples_leaf=5,                # a leaf needs >= 5 genes: stops memorising single genes
        class_weight="balanced_subsample", # hits are rare (3-12%), so up-weight them
        n_jobs=-1,                         # all CPU cores
        random_state=42,
    )

# --- Fill empty cells (trees can't take NaN on older sklearn) ------------------
def prepare_X(X):
    # best_human_match_score empty = no human cousin  -> 0
    # protein_ai empty (12 genes, no protein)        -> 0, flagged by has__protein_ai
    # body_map empty (45 genes, no tissue data)      -> 0
    return X.fillna(0)

# --- What counts as a hit when TRAINING --------------------------------------
# Two versions, we train both and compare:
#   "absolute_yes": hit = absolute_yes, miss = unknown + no. The 1,209 "yes" genes are
#                   left OUT of training (they have some evidence, so not fair to call them misses).
#   "any_yes":      hit = absolute_yes + yes, miss = unknown + no.
def make_training_target(labels, trained_on):
    if trained_on == "absolute_yes":
        keep = labels != "yes"
        hit = labels == "absolute_yes"
    elif trained_on == "any_yes":
        keep = pd.Series(True, index=labels.index)
        hit = labels.isin(["absolute_yes", "yes"])
    else:
        raise ValueError(trained_on)
    return hit[keep].astype(int), keep

# --- Show it ------------------------------------------------------------------
if __name__ == "__main__":
    labels = pd.read_parquet(DATA / "y.parquet")["label"]
    print(make_model(), "\n")
    for t in ["absolute_yes", "any_yes"]:
        y_train, keep = make_training_target(labels, t)
        print(f"trained_on={t:13s}: {keep.sum():,} genes used | hits {y_train.sum():,} | misses {(y_train == 0).sum():,}")
