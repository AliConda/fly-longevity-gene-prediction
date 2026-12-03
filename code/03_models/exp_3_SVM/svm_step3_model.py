"""
EXPERIMENT 3, STEP 3: define the two SVMs. No training yet.

Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_3_SVM/code/svm_step3_model.py"

Two versions:
  "linear": a straight-line boundary through all 2,691 features.
            LinearSVC, C=0.001 (strong smoothing; larger C was slower and worse in my test).
  "rbf":    a curved boundary (RBF kernel). A kernel SVM on 2,691 features x 11,000 genes is very slow,
            so first squash X to 100 summary columns with PCA, then fit the curved SVM on those.
Both: fill empty cells with the column median, then StandardScaler (SVMs need every feature on the same scale).
Everything sits in a Pipeline, so median and scaling are learned from the training folds only.
Score = decision_function = signed distance from the boundary. Bigger = more "hit"-like. We only need the ranking.
"""
from pathlib import Path
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC, SVC

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA = EXPERIMENTS / "shared" / "data"
KINDS = ["linear", "rbf"]

def make_model(kind):
    if kind == "linear":
        svm = LinearSVC(C=0.001, class_weight="balanced", max_iter=5000, random_state=42)
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), svm)
    if kind == "rbf":
        svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             PCA(n_components=100, random_state=42), svm)
    raise ValueError(kind)

# --- What counts as a hit when TRAINING: identical to the forest and XGBoost. ---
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
    for t in ["absolute_yes", "any_yes"]:
        y_train, keep = make_training_target(labels, t)
        print(f"trained_on={t:13s}: hits {int(y_train.sum()):,} | misses {int((y_train == 0).sum()):,}")
    for k in KINDS:
        print(f"\n{k}:", make_model(k))
