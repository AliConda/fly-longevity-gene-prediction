"""
EXPERIMENT 3, STEP 4: train both SVMs fold by fold (train on 4 folds, score the 5th, rotate).
2 SVMs x 2 training versions x 5 folds = 20 fits. Runs on the CPU (sklearn SVMs don't use the GPU).
My test: linear ~40 s per fit, rbf ~10-20 s per fit, so roughly 10 minutes in total.

Run in Jupyter (after step 3):
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_3_SVM/code/svm_step4_fit.py"

Saves results/svm_out_of_fold_scores.csv (one score column per SVM x training version).
"""
import importlib.util, time
from pathlib import Path
import pandas as pd

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA    = EXPERIMENTS / "shared" / "data"
HERE    = EXPERIMENTS / "exp_3_SVM"
RESULTS = HERE / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

_spec = importlib.util.spec_from_file_location("svm_step3", HERE / "code" / "svm_step3_model.py")
step3 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(step3)

X      = pd.read_parquet(DATA / "X.parquet")            # clean X from shared step 1
labels = pd.read_parquet(DATA / "y.parquet")["label"].reindex(X.index)
folds  = pd.read_csv(DATA / "split.csv", index_col="gene_id")["fold"].reindex(X.index)

scores = pd.DataFrame(index=X.index)
for kind in step3.KINDS:
    for trained_on in ["absolute_yes", "any_yes"]:
        y_all, keep = step3.make_training_target(labels, trained_on)
        col = f"score_{kind}_trained_on_{trained_on}"
        scores[col] = float("nan")
        for k in range(5):
            t0 = time.time()
            train, test = keep & (folds != k), folds == k
            y_train = y_all.reindex(X.index[train])
            model = step3.make_model(kind)
            model.fit(X[train], y_train)
            scores.loc[test, col] = model.decision_function(X[test])
            print(f"{kind:6s} {trained_on:13s} fold {k}: trained on {train.sum():,} genes "
                  f"({int(y_train.sum())} hits), scored {test.sum():,} genes, {time.time()-t0:.0f}s")

assert scores.notna().all().all(), "some gene never got a score"
scores.join(labels).join(folds).to_csv(RESULTS / "svm_out_of_fold_scores.csv")
print("\nSaved", RESULTS / "svm_out_of_fold_scores.csv")
